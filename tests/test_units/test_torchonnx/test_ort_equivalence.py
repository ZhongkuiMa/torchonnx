"""Converted modules reproduce ONNX Runtime on attribute-heavy operators.

Each case builds a small ONNX graph, converts it in both vmap modes and
compares the generated module against ONNX Runtime on the same input.
"""

from __future__ import annotations

__docformat__ = "restructuredtext"

import importlib.util

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from torchonnx import TorchONNX


def _value(name: str, shape: list[int], dtype: int = TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, shape)


def _model(nodes, inputs, outputs, initializers=(), opset: int = 20) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, "case", inputs, outputs, list(initializers))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    inferred = {
        value.name: value for value in onnx.shape_inference.infer_shapes(model).graph.output
    }
    for output in model.graph.output:
        if not output.type.tensor_type.HasField("shape"):
            output.CopyFrom(inferred[output.name])
    onnx.checker.check_model(model, full_check=True)
    return model


def _assert_matches_ort(
    model: onnx.ModelProto, feeds: dict[str, np.ndarray], tmp_path, *, exact: bool = False
) -> None:
    path = tmp_path / "case.onnx"
    onnx.save(model, path)
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feeds)
    for vmap_mode in (True, False):
        result = TorchONNX().convert(
            str(path),
            benchmark_name=f"case_{vmap_mode}",
            target_py_path=str(tmp_path / f"case_{vmap_mode}.py"),
            target_pth_path=str(tmp_path / f"case_{vmap_mode}.pth"),
            vmap_mode=vmap_mode,
        )
        spec = importlib.util.spec_from_file_location(f"case_{vmap_mode}", str(result.python_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        net = getattr(module, result.class_name)()
        state = torch.load(result.state_dict_path)
        net.load_state_dict(state)
        for name, buffer in net.named_buffers():
            if name in state:
                assert buffer.dtype == state[name].dtype
        net.eval()
        with torch.no_grad():
            actual = net(*[torch.from_numpy(value) for value in feeds.values()])
        if not isinstance(actual, (tuple, list)):
            actual = [actual]
        for want, got in zip(expected, actual, strict=True):
            if exact:
                np.testing.assert_array_equal(got.numpy(), want, strict=True)
            else:
                np.testing.assert_allclose(got.numpy(), want, rtol=1e-5, atol=1e-5)


def _rand(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


@pytest.mark.parametrize(
    ("attrs", "b_shape"),
    [
        ({}, [3, 4]),
        ({"transB": 1}, [4, 3]),
        ({"transB": 1, "alpha": 0.5, "beta": 2.0}, [4, 3]),
        ({"alpha": -1.5}, [3, 4]),
        ({"alpha": float("inf")}, [3, 4]),
        ({"beta": float("nan")}, [3, 4]),
    ],
)
def test_gemm_with_runtime_weight(attrs, b_shape, tmp_path):
    """Runtime-B Gemm honours transB, alpha and beta."""
    node = helper.make_node("Gemm", ["A", "B", "C"], ["Y"], **attrs)
    model = _model(
        [node],
        [_value("A", [2, 3]), _value("B", b_shape)],
        [_value("Y", [2, 4])],
        [numpy_helper.from_array(_rand(4, seed=2), "C")],
    )
    _assert_matches_ort(model, {"A": _rand(2, 3), "B": _rand(*b_shape, seed=1)}, tmp_path)


def test_gemm_trans_a_with_constant_weight(tmp_path):
    """A transposed Gemm input converts instead of raising."""
    node = helper.make_node("Gemm", ["A", "B", "C"], ["Y"], transA=1, alpha=2.0)
    model = _model(
        [node],
        [_value("A", [3, 2])],
        [_value("Y", [2, 4])],
        [
            numpy_helper.from_array(_rand(3, 4, seed=1), "B"),
            numpy_helper.from_array(_rand(4, seed=2), "C"),
        ],
    )
    _assert_matches_ort(model, {"A": _rand(3, 2)}, tmp_path)


def test_conv_transpose_output_shape_is_rejected(tmp_path):
    """ConvTranspose output_shape changes the padding; refuse instead of ignoring it."""
    node = helper.make_node(
        "ConvTranspose", ["X", "W"], ["Y"], strides=[2, 2], output_shape=[10, 10]
    )
    model = _model(
        [node],
        [_value("X", [1, 2, 5, 5])],
        [_value("Y", [1, 3, 10, 10])],
        [numpy_helper.from_array(_rand(2, 3, 2, 2), "W")],
    )
    with pytest.raises(ValueError, match="output_shape"):
        _assert_matches_ort(model, {"X": _rand(1, 2, 5, 5)}, tmp_path)


@pytest.mark.parametrize("op_type", ["Conv", "ConvTranspose"])
def test_runtime_conv_weight_without_kernel_shape_is_rejected(op_type, tmp_path):
    """A runtime conv weight without kernel_shape raises a conversion error."""
    node = helper.make_node(op_type, ["X", "W"], ["Y"])
    model = _model(
        [node],
        [_value("X", [1, 2, 5, 5]), _value("W", [2, 2, 3, 3])],
        [_value("Y", [1, 2, None, None])],
    )
    with pytest.raises(ValueError, match="runtime weight"):
        _assert_matches_ort(model, {"X": _rand(1, 2, 5, 5), "W": _rand(2, 2, 3, 3)}, tmp_path)


_INT64_MAX = np.iinfo(np.int64).max
_INT64_MIN = np.iinfo(np.int64).min


@pytest.mark.parametrize(
    ("starts", "ends", "axes", "steps"),
    [
        ([1], [3], [-1], [1]),  # negative axis
        ([0, 1], [2, 3], [-2, -1], [1, 1]),
        ([-1], [_INT64_MIN], [1], [-1]),  # full reversal
        ([5], [0], [2], [-2]),  # clamped reversed start
        ([-100], [_INT64_MIN], [2], [-1]),  # start below range clamps to 0
        ([_INT64_MAX], [_INT64_MAX], [1], [1]),  # empty: start past the end
        ([1, 3], [_INT64_MAX, 0], [0, 2], [1, -1]),
    ],
)
def test_constant_slice_matches_onnx_clamping(starts, ends, axes, steps, tmp_path):
    """Literal slicing honours negative axes/steps and INT64 sentinels."""
    inits = [
        numpy_helper.from_array(np.array(v, np.int64), n)
        for v, n in ((starts, "s"), (ends, "e"), (axes, "a"), (steps, "p"))
    ]
    node = helper.make_node("Slice", ["X", "s", "e", "a", "p"], ["Y"])
    model = _model([node], [_value("X", [3, 4, 5])], [_value("Y", None)], inits)
    _assert_matches_ort(model, {"X": _rand(3, 4, 5)}, tmp_path)


@pytest.mark.parametrize(
    ("starts", "ends", "axes", "steps"),
    [
        ([0, 1], [2, 4], [0, 2], [1, 2]),  # two sliced axes
        ([-1], [_INT64_MIN], [1], [-1]),
        ([0], [_INT64_MAX], [-1], [1]),
    ],
)
def test_runtime_slice_matches_onnx(starts, ends, axes, steps, tmp_path):
    """The non-vmap dynamic_slice helper matches ONNX with runtime starts."""
    inits = [
        numpy_helper.from_array(np.array(v, np.int64), n)
        for v, n in ((ends, "e"), (axes, "a"), (steps, "p"))
    ]
    node = helper.make_node("Slice", ["X", "S", "e", "a", "p"], ["Y"])
    model = _model(
        [node],
        [_value("X", [3, 4, 5]), _value("S", [len(starts)], TensorProto.INT64)],
        [_value("Y", None)],
        inits,
    )
    path = tmp_path / "case.onnx"
    onnx.save(model, path)
    feeds = {"X": _rand(3, 4, 5), "S": np.array(starts, np.int64)}
    expected = ort.InferenceSession(str(path)).run(None, feeds)[0]
    result = TorchONNX().convert(
        str(path),
        benchmark_name="case",
        target_py_path=str(tmp_path / "case.py"),
        target_pth_path=str(tmp_path / "case.pth"),
        vmap_mode=False,
    )
    spec = importlib.util.spec_from_file_location("case_runtime", str(result.python_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = getattr(module, result.class_name)()
    net.load_state_dict(torch.load(result.state_dict_path))
    with torch.no_grad():
        actual = net(*[torch.from_numpy(v) for v in feeds.values()])
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize("mode", ["constant", "reflect", "edge", "wrap"])
@pytest.mark.parametrize("pads", [[0, 0, 1, 2, 0, 0, 2, 1], [0, 0, 0, 1, 0, 0, 0, 2]])
def test_pad_modes_match_onnx(mode, pads, tmp_path):
    """ONNX edge/wrap map to torch replicate/circular on the spatial axes."""
    node = helper.make_node("Pad", ["X", "pads"], ["Y"], mode=mode)
    model = _model(
        [node],
        [_value("X", [1, 2, 5, 5])],
        [_value("Y", None)],
        [numpy_helper.from_array(np.array(pads, np.int64), "pads")],
    )
    _assert_matches_ort(model, {"X": _rand(1, 2, 5, 5)}, tmp_path)


def test_pad_reflect_on_channel_axis_is_rejected(tmp_path):
    """Reflect padding of a 4-D batch axis is refused at conversion."""
    node = helper.make_node("Pad", ["X", "pads"], ["Y"], mode="reflect")
    model = _model(
        [node],
        [_value("X", [2, 2, 5, 5])],
        [_value("Y", None)],
        [numpy_helper.from_array(np.array([1, 0, 0, 0, 1, 0, 0, 0], np.int64), "pads")],
    )
    with pytest.raises(RuntimeError, match="cannot pad"):
        _assert_matches_ort(model, {"X": _rand(2, 2, 5, 5)}, tmp_path)


@pytest.mark.parametrize("constant_first", [False, True])
def test_integer_div_truncates_toward_zero(constant_first, tmp_path):
    """Integer Div truncates like ONNX instead of returning a float quotient."""
    names = ["c", "X"] if constant_first else ["X", "c"]
    node = helper.make_node("Div", names, ["Y"])
    value = np.array(7 if constant_first else 2, np.int64)
    model = _model(
        [node],
        [_value("X", [4], TensorProto.INT64)],
        [_value("Y", [4], TensorProto.INT64)],
        [numpy_helper.from_array(value, "c")],
    )
    _assert_matches_ort(model, {"X": np.array([7, -7, 3, -2], np.int64)}, tmp_path)


@pytest.mark.parametrize(
    "attrs",
    [{}, {"start": 1}, {"end": -1}, {"start": -2, "end": 10}, {"start": 5}, {"start": 2, "end": 1}],
)
def test_shape_start_end_match_onnx(attrs, tmp_path):
    """Shape start/end slice the dimension vector with ONNX clamping."""
    node = helper.make_node("Shape", ["X"], ["Y"], **attrs)
    model = _model([node], [_value("X", [1, 2, 3])], [_value("Y", None, TensorProto.INT64)])
    _assert_matches_ort(model, {"X": _rand(1, 2, 3)}, tmp_path)


@pytest.mark.parametrize(
    ("target", "allowzero", "out_shape"),
    [
        ([0, 3, 0], 0, [2, 3, 4]),  # copy dims 0 and 2
        ([0, -1], 0, [2, 12]),
        ([2, 12], 1, [2, 12]),
        ([0, 4], 1, None),  # literal zero needs an empty input
    ],
)
def test_reshape_zero_semantics_match_onnx(target, allowzero, out_shape, tmp_path):
    """Reshape copies a 0 dim by default and keeps it literal with allowzero=1."""
    in_shape = [0, 2, 4] if out_shape is None else [2, 3, 4]
    node = helper.make_node("Reshape", ["X", "shape"], ["Y"], allowzero=allowzero)
    model = _model(
        [node],
        [_value("X", in_shape)],
        [_value("Y", out_shape or [0, 4])],
        [numpy_helper.from_array(np.array(target, np.int64), "shape")],
        opset=14,
    )
    _assert_matches_ort(model, {"X": _rand(*in_shape)}, tmp_path)


@pytest.mark.parametrize(
    ("declared", "actual", "target", "output"),
    [
        ([2, 6], (2, 6), [3, -1], [3, 4]),
        ([1, 12], (1, 12), [3, -1], [3, 4]),
        ([12], (12,), [3, -1], [3, 4]),
        ([12], (12,), [0, -1], [12, 1]),
        (["N", 6], (2, 6), [3, -1], [3, None]),
        (["N", 6], (2, 6), [0, -1], ["N", 6]),
        ([2, 3, 2], (2, 3, 2), [2, -1], [2, 6]),
    ],
)
def test_reshape_infers_the_second_axis_without_assuming_a_batch(
    declared, actual, target, output, tmp_path
):
    """A two-axis target can change the leading extent or increase the rank."""
    model = _model(
        [helper.make_node("Reshape", ["X", "shape"], ["Y"])],
        [_value("X", declared)],
        [_value("Y", output)],
        [numpy_helper.from_array(np.array(target, np.int64), "shape")],
    )
    _assert_matches_ort(model, {"X": _rand(*actual)}, tmp_path, exact=True)


def test_reshape_copies_symbolic_dim(tmp_path):
    """A 0 over a symbolic input dim reads the runtime extent."""
    node = helper.make_node("Reshape", ["X", "shape"], ["Y"])
    model = _model(
        [node],
        [_value("X", ["N", 3, 4])],
        [_value("Y", ["N", 12])],
        [numpy_helper.from_array(np.array([0, 12], np.int64), "shape")],
    )
    _assert_matches_ort(model, {"X": _rand(5, 3, 4)}, tmp_path)


@pytest.mark.parametrize(
    ("indices", "axis"),
    [
        ([-1, 0, -2], 1),  # negative constant vector
        ([[0, -1], [1, 2]], -1),  # negative axis, 2-D indices
        ([[1, 0]], -2),
    ],
)
def test_constant_gather_negative_indices_and_axis(indices, axis, tmp_path):
    """Constant Gather indices count from the end; negative axes keep the shape."""
    node = helper.make_node("Gather", ["X", "i"], ["Y"], axis=axis)
    model = _model(
        [node],
        [_value("X", [2, 3])],
        [_value("Y", None)],
        [numpy_helper.from_array(np.array(indices, np.int64), "i")],
    )
    _assert_matches_ort(model, {"X": _rand(2, 3)}, tmp_path)


@pytest.mark.parametrize("axis", [0, -1])
def test_runtime_gather_negative_indices(axis, tmp_path):
    """Runtime Gather indices may be negative, as in ONNX."""
    node = helper.make_node("Gather", ["X", "I"], ["Y"], axis=axis)
    model = _model(
        [node],
        [_value("X", [3, 3]), _value("I", [2, 2], TensorProto.INT64)],
        [_value("Y", None)],
    )
    path = tmp_path / "case.onnx"
    onnx.save(model, path)
    feeds = {"X": _rand(3, 3), "I": np.array([[-1, 0], [2, -3]], np.int64)}
    expected = ort.InferenceSession(str(path)).run(None, feeds)[0]
    result = TorchONNX().convert(
        str(path),
        benchmark_name="case",
        target_py_path=str(tmp_path / "case.py"),
        target_pth_path=str(tmp_path / "case.pth"),
        vmap_mode=False,
    )
    spec = importlib.util.spec_from_file_location("case_gather", str(result.python_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = getattr(module, result.class_name)()
    with torch.no_grad():
        actual = net(*[torch.from_numpy(v) for v in feeds.values()])
    np.testing.assert_array_equal(actual.numpy(), expected)


def test_scalar_gather_out_of_range_index_raises(tmp_path):
    """An INT64_MAX scalar index is out of range, not an alias of -1."""
    node = helper.make_node("Gather", ["X", "i"], ["Y"], axis=1)
    model = _model(
        [node],
        [_value("X", [2, 3])],
        [_value("Y", None)],
        [numpy_helper.from_array(np.array(_INT64_MAX, np.int64), "i")],
    )
    path = tmp_path / "case.onnx"
    onnx.save(model, path)
    result = TorchONNX().convert(
        str(path),
        benchmark_name="case",
        target_py_path=str(tmp_path / "case.py"),
        target_pth_path=str(tmp_path / "case.pth"),
    )
    spec = importlib.util.spec_from_file_location("case_gather_oob", str(result.python_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = getattr(module, result.class_name)()
    net.load_state_dict(torch.load(result.state_dict_path))
    with pytest.raises(IndexError), torch.no_grad():
        net(torch.from_numpy(_rand(2, 3)))


@pytest.mark.parametrize(
    "value",
    [
        None,
        np.int64(2**53 + 1),
        np.True_,
        np.float32(-np.inf),
        np.float32(np.inf),
        np.float32(np.nan),
        np.float64(-np.inf),
        np.float64(np.inf),
        np.float64(np.nan),
    ],
)
def test_constant_of_shape_preserves_fill_and_dtype(tmp_path, value):
    attrs = {} if value is None else {"value": numpy_helper.from_array(np.array([value]))}
    dtype = TensorProto.FLOAT if value is None else helper.np_dtype_to_tensor_dtype(value.dtype)
    model = _model(
        [helper.make_node("ConstantOfShape", ["size"], ["Y"], **attrs)],
        [_value("X", [1])],
        [_value("Y", [2, 3], dtype)],
        [numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "size")],
    )
    _assert_matches_ort(model, {"X": _rand(1)}, tmp_path, exact=True)


def test_negative_infinity_mask_preserves_softmax_probabilities(tmp_path):
    fill = numpy_helper.from_array(np.array([-np.inf], dtype=np.float32))
    model = _model(
        [
            helper.make_node("ConstantOfShape", ["size"], ["fill"], value=fill),
            helper.make_node("Where", ["mask", "X", "fill"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["Y"], axis=-1),
        ],
        [_value("X", [1, 10])],
        [_value("Y", [1, 10])],
        [
            numpy_helper.from_array(np.array([1, 10], dtype=np.int64), "size"),
            numpy_helper.from_array(np.array([[True, False] * 5]), "mask"),
        ],
    )
    _assert_matches_ort(model, {"X": np.zeros((1, 10), np.float32)}, tmp_path, exact=True)


@pytest.mark.parametrize("value", [-np.inf, np.inf, np.nan, np.finfo(np.float32).max])
def test_float_scalar_initializer_preserves_arithmetic(tmp_path, value):
    model = _model(
        [helper.make_node("Add", ["X", "bias"], ["Y"])],
        [_value("X", [2])],
        [_value("Y", [2])],
        [numpy_helper.from_array(np.array(value, np.float32), "bias")],
    )
    _assert_matches_ort(model, {"X": _rand(2)}, tmp_path, exact=True)


def test_negative_zero_divisor_preserves_the_sign_of_infinities(tmp_path):
    model = _model(
        [helper.make_node("Div", ["X", "denominator"], ["Y"])],
        [_value("X", [2])],
        [_value("Y", [2])],
        [numpy_helper.from_array(np.array(-0.0, np.float32), "denominator")],
    )
    _assert_matches_ort(model, {"X": np.array([1.0, -1.0], np.float32)}, tmp_path, exact=True)


def test_clip_accepts_infinite_scalar_limits(tmp_path):
    model = _model(
        [helper.make_node("Clip", ["X", "low", "high"], ["Y"])],
        [_value("X", [2])],
        [_value("Y", [2])],
        [
            numpy_helper.from_array(np.array(-np.inf, np.float32), "low"),
            numpy_helper.from_array(np.array(np.inf, np.float32), "high"),
        ],
    )
    _assert_matches_ort(model, {"X": _rand(2)}, tmp_path, exact=True)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    ("dtype", "start", "limit", "step", "size"),
    [
        (np.int32, 0, 3, 1, 3),
        (np.int64, 2**53 + 1, 2**53 + 5, 1, 4),
        (np.float32, 0, 3, 1, 3),
        (np.float64, 0, 3, 1, 3),
        (np.int64, 3, 1, 1, 0),
        (np.int32, 0, 3, -1, 0),
        (np.float32, 3, 1, 1, 0),
        (np.float64, 0, 3, -1, 0),
        (np.float32, 10, 11, 0.1, 10),
        (np.float64, 11, 10, -0.1, 10),
        (np.float32, 0, 0.3, 0.1, 4),
    ],
)
def test_range_preserves_dtype_length_and_accumulation(
    tmp_path, dynamic, dtype, start, limit, step, size
):
    elem_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    values = {
        "start": np.array(start, dtype=dtype),
        "limit": np.array(limit, dtype=dtype),
        "step": np.array(step, dtype=dtype),
    }
    feeds = {"limit": values["limit"]} if dynamic else {"X": _rand(1)}
    inputs = [_value("limit", [], elem_type)] if dynamic else [_value("X", [1])]
    constants = [
        numpy_helper.from_array(value, name) for name, value in values.items() if name not in feeds
    ]
    model = _model(
        [helper.make_node("Range", list(values), ["Y"])],
        inputs,
        [_value("Y", [size], elem_type)],
        constants,
    )
    _assert_matches_ort(model, feeds, tmp_path, exact=True)


def test_bfloat16_initializer_keeps_generated_buffer_dtype(tmp_path):
    fill = helper.make_tensor("B", TensorProto.BFLOAT16, [2], [1.0, -2.5])
    model = _model(
        [
            helper.make_node("Cast", ["B"], ["C"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["X", "C"], ["Y"]),
        ],
        [_value("X", [2])],
        [_value("Y", [2])],
        [fill],
    )
    _assert_matches_ort(model, {"X": np.zeros(2, dtype=np.float32)}, tmp_path, exact=True)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_unsigned_initializer_keeps_low_bits_across_casts(tmp_path, dtype):
    values = np.array([1, np.iinfo(dtype).max - 252], dtype=dtype)
    model = _model(
        [
            helper.make_node("Cast", ["W"], ["C"], to=TensorProto.UINT8),
            helper.make_node(
                "Cast", ["C"], ["Y"], to=helper.np_dtype_to_tensor_dtype(values.dtype)
            ),
        ],
        [_value("X", [1])],
        [_value("Y", [2], helper.np_dtype_to_tensor_dtype(values.dtype))],
        [numpy_helper.from_array(values, "W")],
    )
    _assert_matches_ort(model, {"X": _rand(1)}, tmp_path, exact=True)

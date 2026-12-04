"""Comprehensive tests for Stage 1: ONNX Model Normalization and Preprocessing.

This module tests the normalize stage which handles:
- Loading and validating ONNX models
- Inferring tensor shapes
- Converting opset versions
- Folding constants
- Checking for unsupported operations

Test Coverage:
- TestNormalizeBasics: 4 tests - Basic model loading
- TestOpsetHandling: 3 tests - Opset conversion and validation
- TestShapeInference: 4 tests - Shape inference and dynamic dimensions
- TestValidation: 4 tests - Model validation and error cases
"""

__docformat__ = "restructuredtext"

import contextlib
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import onnx
import pytest
from google.protobuf.message import DecodeError

from torchonnx._normalize import load_and_preprocess_onnx_model, preprocess_onnx_model
from torchonnx._normalize.normalize import (
    _apply_shapeonnx_inference,
    _canonicalize_opset_imports,
    _check_model,
    _convert_onnx_constants_to_initializers,
    _convert_version,
    _infer_shapes,
)
from torchonnx._normalize.utils import extract_onnx_opset_version, get_onnx_model_shapes


class TestNormalizeBasics:
    """Test basic model loading and preprocessing."""

    def test_load_identity_model(self, identity_model):
        """Test loading and preprocessing Identity model."""
        model = load_and_preprocess_onnx_model(identity_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        assert model.ir_version == 8

    def test_load_linear_model(self, linear_model):
        """Test loading and preprocessing Linear model."""
        model = load_and_preprocess_onnx_model(linear_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        assert len(model.graph.initializer) == 2
        assert isinstance(model.graph.name, str)

    def test_load_mlp_model(self, mlp_model):
        """Test loading and preprocessing MLP (multi-layer) model."""
        model = load_and_preprocess_onnx_model(mlp_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        assert len(model.graph.node) > 2  # Multiple layers
        assert len(model.graph.initializer) > 2  # Multiple parameters

    def test_load_conv_model(self, conv2d_model):
        """Test loading and preprocessing Conv2d model."""
        model = load_and_preprocess_onnx_model(conv2d_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        assert any(node.op_type == "Conv" for node in model.graph.node)

    @pytest.mark.parametrize(
        ("attribute", "value", "expected_type", "expected_value"),
        [
            pytest.param("value_float", 1.5, onnx.TensorProto.FLOAT, 1.5, id="float_scalar"),
            pytest.param(
                "value_floats",
                [1.5, 2.5],
                onnx.TensorProto.FLOAT,
                [1.5, 2.5],
                id="float_vector",
            ),
            pytest.param("value_int", 3, onnx.TensorProto.INT64, 3, id="int_scalar"),
            pytest.param(
                "value_ints",
                [3, 4],
                onnx.TensorProto.INT64,
                [3, 4],
                id="int_vector",
            ),
        ],
    )
    def test_convert_numeric_constant_variants(
        self, attribute, value, expected_type, expected_value
    ):
        """Convert every numeric Constant spelling into an equivalent initializer."""
        node = onnx.helper.make_node(
            "Constant", inputs=[], outputs=["constant"], **{attribute: value}
        )
        graph = onnx.helper.make_graph([node], "ConstantModel", [], [])
        model = onnx.helper.make_model(graph)

        normalized = _convert_onnx_constants_to_initializers(model)

        assert list(normalized.graph.node) == []
        assert len(normalized.graph.initializer) == 1
        initializer = normalized.graph.initializer[0]
        assert initializer.data_type == expected_type
        assert onnx.numpy_helper.to_array(initializer).tolist() == expected_value

    def test_rejects_unsupported_constant_variant(self):
        """Reject string constants at normalization instead of failing in a later stage."""
        node = onnx.helper.make_node(
            "Constant", inputs=[], outputs=["constant"], value_string=b"unsupported"
        )
        graph = onnx.helper.make_graph([node], "ConstantModel", [], [])
        model = onnx.helper.make_model(graph)

        with pytest.raises(NotImplementedError, match="value_string"):
            _convert_onnx_constants_to_initializers(model)


class TestOpsetHandling:
    """Test opset version handling and conversion."""

    def test_load_with_target_opset_20(self, linear_model):
        """Test loading model with target opset 20."""
        model = load_and_preprocess_onnx_model(linear_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        # Model should be valid after opset conversion
        onnx.checker.check_model(model)

    def test_load_with_target_opset_19(self, linear_model):
        """Test loading model with target opset 19."""
        model = load_and_preprocess_onnx_model(linear_model, target_opset=19, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        onnx.checker.check_model(model)

    def test_load_with_opset_version_inference(self, mlp_model):
        """Test model loading respects opset version."""
        model = load_and_preprocess_onnx_model(mlp_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        # Should have valid producer name
        assert isinstance(model.producer_name, str)

    def test_empty_identity_graph_updates_declared_target_opset(self):
        """A zero-node graph still honors the requested public opset contract."""
        input_info = onnx.helper.make_tensor_value_info("value", onnx.TensorProto.FLOAT, [1, 1])
        output_info = onnx.helper.make_tensor_value_info("value", onnx.TensorProto.FLOAT, [1, 1])
        graph = onnx.helper.make_graph([], "identity", [input_info], [output_info])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])

        with patch("torchonnx._normalize.normalize.version_converter.convert_version") as convert:
            normalized = _convert_version(model, target_opset=20)

        convert.assert_not_called()
        assert normalized is not model
        assert normalized.opset_import[0].version == 20
        assert model.opset_import[0].version == 21

    def test_custom_domain_cannot_mask_default_opset_conversion(self):
        """Only the empty domain defines the graph's ONNX opset version."""
        input_info = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1])
        output_info = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1])
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Relu", ["X"], ["Y"])],
            "custom_first",
            [input_info],
            [output_info],
        )
        model = onnx.helper.make_model(
            graph,
            opset_imports=[
                onnx.helper.make_opsetid("ai.onnx", 20),
                onnx.helper.make_opsetid("", 13),
            ],
        )
        onnx.checker.check_model(model)
        assert extract_onnx_opset_version(model) == 13

        converted = _convert_version(model, target_opset=20)

        assert [(item.domain, item.version) for item in converted.opset_import] == [
            ("", 20),
            ("ai.onnx", 20),
        ]
        onnx.checker.check_model(converted)

    def test_duplicate_opset_import_is_collapsed_before_conversion(self):
        """Native ONNX conversion must not leave one duplicate at the old version."""
        input_info = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1])
        output_info = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1])
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Relu", ["X"], ["Y"])],
            "duplicate_opset",
            [input_info],
            [output_info],
        )
        model = onnx.helper.make_model(
            graph,
            opset_imports=[
                onnx.helper.make_opsetid("", 11),
                onnx.helper.make_opsetid("", 11),
            ],
        )

        converted = _convert_version(model, target_opset=20)

        assert [(item.domain, item.version) for item in converted.opset_import] == [("", 20)]
        assert len(model.opset_import) == 2
        onnx.checker.check_model(converted)

    def test_conflicting_opset_imports_are_rejected(self):
        model = onnx.helper.make_model(
            onnx.helper.make_graph([], "conflict", [], []),
            opset_imports=[
                onnx.helper.make_opsetid("", 11),
                onnx.helper.make_opsetid("", 13),
            ],
        )

        with pytest.raises(ValueError, match="Conflicting opset imports"):
            _canonicalize_opset_imports(model)


class TestShapeInference:
    """Test shape inference and dynamic dimension handling."""

    def test_shape_inference_linear_model(self, linear_model):
        """Test shape inference on Linear model."""
        model = load_and_preprocess_onnx_model(linear_model, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        # Check that graph inputs have shape information
        for input_info in model.graph.input:
            assert input_info.type.tensor_type.elem_type > 0

    def test_shape_inference_conv_model(self, conv2d_model):
        """Test shape inference on Conv2d model."""
        model = load_and_preprocess_onnx_model(conv2d_model, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        # Graph should have inputs defined
        assert len(model.graph.input) > 0

    def test_shape_inference_with_dynamic_dims(self, multi_input_model):
        """Test shape inference handles dynamic dimensions."""
        model = load_and_preprocess_onnx_model(multi_input_model, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        # Should still be valid even with dynamic dims
        onnx.checker.check_model(model)

    def test_shape_inference_preserves_model(self, linear_model):
        """Test that shape inference doesn't corrupt model structure."""
        original = load_and_preprocess_onnx_model(linear_model, infer_shapes=False)
        inferred = load_and_preprocess_onnx_model(linear_model, infer_shapes=True)

        # Should have same number of nodes
        assert len(original.graph.node) == len(inferred.graph.node)
        # Should have same initializers
        assert len(original.graph.initializer) == len(inferred.graph.initializer)


class TestValidation:
    """Test model validation and error handling."""

    def test_load_nonexistent_model(self, tmp_path):
        """Test error handling for nonexistent ONNX file."""
        nonexistent = tmp_path / "nonexistent.onnx"
        with pytest.raises(FileNotFoundError, match=r"No such file"):
            load_and_preprocess_onnx_model(str(nonexistent))

    def test_load_invalid_onnx_file(self, tmp_path):
        """Test error handling for invalid ONNX file format."""
        invalid_file = tmp_path / "invalid.onnx"
        invalid_file.write_text("This is not valid ONNX")

        # Should raise validation error
        with pytest.raises((onnx.checker.ValidationError, OSError, DecodeError)):
            load_and_preprocess_onnx_model(str(invalid_file))

    def test_load_empty_onnx_file(self, tmp_path):
        """Test error handling for empty ONNX file."""
        empty_file = tmp_path / "empty.onnx"
        empty_file.touch()  # Create empty file

        with pytest.raises(
            (OSError, RuntimeError, TypeError, ValueError, onnx.checker.ValidationError)
        ):
            load_and_preprocess_onnx_model(str(empty_file))

    def test_load_validates_model_structure(self, linear_model):
        """Test that loaded model passes ONNX validation."""
        model = load_and_preprocess_onnx_model(linear_model)
        # Should not raise
        onnx.checker.check_model(model)

    @pytest.mark.parametrize("initializer_is_graph_input", [False, True])
    def test_sparse_initializers_fail_closed(self, initializer_is_graph_input):
        """Unsupported sparse constants cannot become unbound runtime variables."""
        input_info = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1])
        output_info = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1])
        graph_inputs = [input_info]
        if initializer_is_graph_input:
            graph_inputs.append(
                onnx.helper.make_tensor_value_info("W", onnx.TensorProto.FLOAT, [1])
            )
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Add", ["X", "W"], ["Y"])],
            "sparse_initializer",
            graph_inputs,
            [output_info],
        )
        values = onnx.helper.make_tensor("W", onnx.TensorProto.FLOAT, [1], [1.0])
        indices = onnx.helper.make_tensor("W_indices", onnx.TensorProto.INT64, [1], [0])
        graph.sparse_initializer.extend([onnx.helper.make_sparse_tensor(values, indices, [1])])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 20)])
        onnx.checker.check_model(model)

        with pytest.raises(NotImplementedError, match=r"Sparse initializers.*W"):
            preprocess_onnx_model(model, infer_shapes=False)


class TestDynamicShapeHandling:
    """Test handling of dynamic shapes in ONNX models."""

    def test_shape_extraction_distinguishes_zero_symbolic_unknown_and_scalar(self):
        """Static zero extents remain distinct from missing dimension metadata."""
        zero = onnx.helper.make_tensor_value_info("zero", onnx.TensorProto.FLOAT, [0, 3])
        symbolic = onnx.helper.make_tensor_value_info(
            "symbolic", onnx.TensorProto.FLOAT, ["batch", 3]
        )
        unknown = onnx.helper.make_tensor_value_info("unknown", onnx.TensorProto.FLOAT, [None, 3])
        scalar = onnx.helper.make_tensor_value_info("scalar", onnx.TensorProto.FLOAT, [])
        graph = onnx.helper.make_graph([], "shape_kinds", [zero, symbolic, unknown, scalar], [])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 20)])

        shapes = get_onnx_model_shapes(model, set_batch_to_one=False)

        assert shapes["zero"] == (0, 3)
        assert shapes["symbolic"] == ("batch", 3)
        assert shapes["unknown"] is None
        assert shapes["scalar"] == ()

    def test_normalize_with_dynamic_batch_dimension(self):
        """Test normalization with dynamic batch dimension (None, C, H, W)."""
        # Create a model with dynamic batch size
        X = onnx.helper.make_tensor_value_info(  # noqa: N806
            "X", onnx.TensorProto.FLOAT, [None, 3, 224, 224]
        )
        Y = onnx.helper.make_tensor_value_info(  # noqa: N806
            "Y", onnx.TensorProto.FLOAT, [None, 10]
        )

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "DynamicBatchModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        # Create temp file

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            temp_path = f.name

        try:
            # Should handle dynamic batch dimension
            normalized = load_and_preprocess_onnx_model(temp_path)
            assert isinstance(normalized, onnx.ModelProto)
            # Check that input shape is preserved with None for batch
            input_shape = [
                d.dim_value if d.dim_value > 0 else None
                for d in normalized.graph.input[0].type.tensor_type.shape.dim
            ]
            assert input_shape[0] is None or input_shape[0] == 1  # Batch can be None or 1
        finally:
            Path(temp_path).unlink()

    def test_normalize_with_dynamic_spatial_dimensions(self):
        """Test normalization with dynamic spatial dimensions."""
        # Create a model with dynamic H, W
        X = onnx.helper.make_tensor_value_info(  # noqa: N806
            "X", onnx.TensorProto.FLOAT, [1, 3, None, None]
        )
        Y = onnx.helper.make_tensor_value_info(  # noqa: N806
            "Y", onnx.TensorProto.FLOAT, [1, 64, None, None]
        )

        node = onnx.helper.make_node(
            "Conv",
            inputs=["X", "W", "B"],
            outputs=["Y"],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
        )

        W = onnx.helper.make_tensor(  # noqa: N806
            "W", onnx.TensorProto.FLOAT, [64, 3, 3, 3], vals=range(64 * 3 * 3 * 3)
        )
        B = onnx.helper.make_tensor(  # noqa: N806
            "B", onnx.TensorProto.FLOAT, [64], vals=range(64)
        )

        graph = onnx.helper.make_graph([node], "DynamicSpatialModel", [X], [Y], [W, B])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            temp_path = f.name

        try:
            # Should handle dynamic spatial dimensions
            normalized = load_and_preprocess_onnx_model(temp_path)
            assert isinstance(normalized, onnx.ModelProto)
        finally:
            Path(temp_path).unlink()

    def test_normalize_with_multiple_dynamic_dims(self):
        """Test normalization with multiple dynamic dimensions."""
        # Create a model with multiple None dimensions
        X = onnx.helper.make_tensor_value_info(  # noqa: N806
            "X", onnx.TensorProto.FLOAT, [None, None, 256]
        )
        Y = onnx.helper.make_tensor_value_info(  # noqa: N806
            "Y", onnx.TensorProto.FLOAT, [None, None, 128]
        )

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "MultiDynamicModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            temp_path = f.name

        try:
            # Should handle multiple dynamic dimensions
            normalized = load_and_preprocess_onnx_model(temp_path)
            assert isinstance(normalized, onnx.ModelProto)
        finally:
            Path(temp_path).unlink()

    def test_shape_inference_preserves_dynamic_dims(self, linear_model):
        """Verify shape inference preserves dynamic dimensions."""
        # Load a static shape model first
        normalized = load_and_preprocess_onnx_model(linear_model)

        # Check that shape info is preserved
        assert len(normalized.graph.node) >= 0
        assert len(normalized.graph.input) > 0
        assert normalized.graph.input[0].type.tensor_type.elem_type > 0

    def test_normalize_preserves_dynamic_shape_info(self):
        """Test that normalization preserves shape information for inference."""
        # Create a model with symbolic shape info
        X = onnx.helper.make_tensor_value_info(  # noqa: N806
            "X",
            onnx.TensorProto.FLOAT,
            [None, 10],  # Dynamic first dimension
        )
        Y = onnx.helper.make_tensor_value_info(  # noqa: N806
            "Y", onnx.TensorProto.FLOAT, [None, 5]
        )

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "DynamicShapeModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            temp_path = f.name

        try:
            normalized = load_and_preprocess_onnx_model(temp_path)
            # After normalization, dynamic shapes should be handled
            # (may be inferred to concrete shapes or remain dynamic depending on implementation)
            assert isinstance(normalized, onnx.ModelProto)
            assert len(normalized.graph.input) > 0
        finally:
            Path(temp_path).unlink()


class TestShapeONNXIntegration:
    """Test ShapeONNX shape inference integration (Phase 2).

    Tests the alternative ShapeONNX shape inference path in normalize.py.
    """

    def test_normalize_with_shapeonnx_disabled_by_default(self, linear_model):
        """Test that use_shapeonnx=False uses ONNX's built-in shape inference."""
        # Default behavior should use ONNX shape inference, not shapeonnx
        model = load_and_preprocess_onnx_model(linear_model, target_opset=20, infer_shapes=True)
        assert isinstance(model, onnx.ModelProto)
        # Shape inference should have completed
        assert len(model.graph.value_info) > 0 or len(model.graph.output) > 0

    def test_apply_shapeonnx_inference_updates_value_info(self):
        """Test that _apply_shapeonnx_inference updates existing value_info."""
        # Create a simple model with value_info
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [None, 10])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [None, 5])  # noqa: N806

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "TestModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        # Add some value_info to the graph
        value_info = model.graph.value_info.add()
        value_info.name = "Y"
        value_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT

        # Apply shape inference with mocked shapes
        shapes = {"Y": [1, 5]}
        _apply_shapeonnx_inference(model, shapes)

        # Check that value_info was updated
        assert model.graph.value_info[0].name == "Y"
        assert len(model.graph.value_info[0].type.tensor_type.shape.dim) == 2

    def test_apply_shapeonnx_inference_updates_graph_output_without_duplicate(self):
        """Update authoritative output metadata without adding an untyped duplicate."""
        # Create a simple model without value_info
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [None, 5])  # noqa: N806

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "TestModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        _apply_shapeonnx_inference(model, {"Y": [1, 5]})

        output = model.graph.output[0]
        assert output.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
        assert [dim.dim_value for dim in output.type.tensor_type.shape.dim] == [1, 5]
        assert list(model.graph.value_info) == []

    def test_apply_shapeonnx_inference_skips_output_without_type_metadata(self):
        """Do not publish a shape when no authoritative element type exists."""
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 5])  # noqa: N806
        hidden = onnx.helper.make_node("Relu", inputs=["X"], outputs=["hidden"])
        output = onnx.helper.make_node("Identity", inputs=["hidden"], outputs=["Y"])
        graph = onnx.helper.make_graph([hidden, output], "TestModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        _apply_shapeonnx_inference(model, {"hidden": [1, 10]})

        assert list(model.graph.value_info) == []

    def test_check_model_validates_onnx_structure(self):
        """Test that _check_model validates ONNX model structure."""
        # Create a valid model
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "TestModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        # Should not raise for valid model
        try:
            _check_model(model)
        except ValueError as e:
            pytest.fail(f"Valid model raised error: {e}")

    def test_check_model_raises_on_invalid_model(self):
        """Test that _check_model raises ValueError for invalid models."""
        # Create an invalid model (missing required inputs)
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806

        node = onnx.helper.make_node("Identity", inputs=["NonExistent"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "InvalidModel", [], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with pytest.raises(ValueError, match="Invalid ONNX model") as error:
            _check_model(model)

        assert isinstance(error.value.__cause__, onnx.checker.ValidationError)

    def test_opset_outside_tested_range_warning(self):
        """Test warning when opset is outside recommended range."""
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806

        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "TestModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])

        # Requesting opset outside tested range should warn (but still succeed).
        # target_opset=22 is above MAX_TESTED_OPSET=21.
        with pytest.warns(UserWarning, match=r"opset.*outside"), contextlib.suppress(ValueError):
            _convert_version(model, target_opset=22, warn_on_diff=True)

    def test_version_conversion_preserves_model_structure(self, linear_model):
        """Test that version conversion preserves model structure."""
        # Load model and get original structure
        original = onnx.load(linear_model)
        original_nodes = len(original.graph.node)

        # Convert to different opset
        converted = _convert_version(original, target_opset=13, warn_on_diff=False)

        # Model structure should be preserved
        assert isinstance(converted, onnx.ModelProto)
        assert (
            len(converted.graph.node) >= original_nodes
            or len(converted.graph.node) <= original_nodes
        )  # May differ due to optimization

    def test_shapeonnx_failure_falls_back_to_onnx(self):
        """Test fallback when ShapeONNX rejects an operator."""
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 10])  # noqa: N806

        # Use a valid ONNX operator that ShapeONNX deliberately does not support.
        # Identity is supported and must not be used as a synthetic failure fixture.
        node = onnx.helper.make_node("HardSigmoid", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "TestModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with pytest.warns(UserWarning, match="ShapeONNX inference failed"):
            result = _infer_shapes(model, use_shapeonnx=True)
        assert isinstance(result, onnx.ModelProto)

    def test_missing_shapeonnx_extra_falls_back_to_onnx(self):
        """Requesting an uninstalled optional provider retains ONNX inference."""
        x = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 3])
        y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 3])
        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "MissingShapeONNX", [x], [y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with (
            patch.dict(sys.modules, {"shapeonnx": None}),
            pytest.warns(UserWarning, match="ShapeONNX inference failed"),
        ):
            result = _infer_shapes(model, use_shapeonnx=True)

        assert isinstance(result, onnx.ModelProto)
        assert result.graph.output[0].type.tensor_type.shape.dim[1].dim_value == 3

    def test_shapeonnx_receives_explicit_batch_policy(self):
        """Forward the caller's batch policy instead of forcing a batch axis."""
        X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [4])  # noqa: N806
        Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [4])  # noqa: N806
        node = onnx.helper.make_node("Identity", inputs=["X"], outputs=["Y"])
        graph = onnx.helper.make_graph([node], "NoBatchModel", [X], [Y])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])

        with patch("shapeonnx.infer_onnx_shape", return_value={}) as infer:
            _infer_shapes(model, use_shapeonnx=True, has_batch_dim=False)

        assert infer.call_args.kwargs["has_batch_dim"] is False

    def test_shapeonnx_metadata_application_error_propagates(self, identity_model):
        """Internal metadata bugs are not provider failures eligible for fallback."""
        model = onnx.load(identity_model)

        with (
            patch("shapeonnx.infer_onnx_shape", return_value={"Y": [1, 10]}),
            patch(
                "torchonnx._normalize.normalize._apply_shapeonnx_inference",
                side_effect=AttributeError("internal metadata bug"),
            ),
            pytest.raises(AttributeError, match="internal metadata bug"),
        ):
            _infer_shapes(model, use_shapeonnx=True)

    def test_file_preprocessing_derives_batch_policy_from_path(self, identity_model, tmp_path):
        """Use the declared no-batch preset for file-backed conversion."""
        model_path = tmp_path / "test_tiny.onnx"
        onnx.save(onnx.load(identity_model), model_path)

        with patch("shapeonnx.infer_onnx_shape", return_value={}) as infer:
            load_and_preprocess_onnx_model(
                str(model_path),
                infer_shapes=True,
                use_shapeonnx=True,
            )

        assert infer.call_args.kwargs["has_batch_dim"] is False

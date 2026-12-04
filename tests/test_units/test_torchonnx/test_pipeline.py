"""Tests for pipeline integration and stage-to-stage communication.

This module tests how different stages of the compilation pipeline work together:
- Normalize -> Build stage integration
- Build -> Analyze stage (when semantic IR generation is fixed)
- Analyze -> Generate stage (when semantic IR generation is fixed)
- Full pipeline end-to-end
- Main convert() API end-to-end conversion

Test Coverage:
- TestTorchONNXInitialization: 3 tests - Main converter class
- TestNormalizeToBuild: 3 tests - Stage 1 to Stage 2
- TestBuildProperties: 2 tests - IR property preservation
- TestPipelineErrorPropagation: 2 tests - Error handling across stages
- TestConvertAPI: 10 tests - Full convert() pipeline validation
"""

__docformat__ = "restructuredtext"

import importlib.util
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

import torchonnx
from torchonnx import ConversionResult
from torchonnx._build import build_model_ir
from torchonnx._normalize import load_and_preprocess_onnx_model
from torchonnx._torchonnx import (
    TorchONNX,
    _lock_path_for_output,
    _write_conversion_outputs,
)


def test_public_api_is_exact() -> None:
    """Keep the supported root facade explicit and deterministic."""
    assert torchonnx.__all__ == [
        "BENCHMARKS_WITHOUT_BATCH_DIM",
        "ConversionResult",
        "ONNXModelInterface",
        "ONNXTensorInterface",
        "TorchONNX",
        "__version__",
        "has_batch_dim",
        "inspect_model_interface",
    ]


class TestTorchONNXInitialization:
    """Test TorchONNX main converter class."""

    def test_initialization_default(self):
        """Test TorchONNX initialization with defaults."""
        converter = TorchONNX()
        assert converter.verbose is False
        assert converter.use_shapeonnx is False

    def test_initialization_with_options(self):
        """Test TorchONNX initialization with options."""
        converter = TorchONNX(verbose=True, use_shapeonnx=True)
        assert converter.verbose is True
        assert converter.use_shapeonnx is True

    def test_initialization_options_independent(self):
        """Test that converter options don't interfere with each other."""
        c1 = TorchONNX(verbose=True, use_shapeonnx=False)
        c2 = TorchONNX(verbose=False, use_shapeonnx=True)
        assert c1.verbose is True
        assert c1.use_shapeonnx is False
        assert c2.verbose is False
        assert c2.use_shapeonnx is True


class TestNormalizeToBuild:
    """Test integration between Normalize and Build stages."""

    def test_normalize_to_build_pipeline(self, identity_model):
        """Test pipeline from normalize to build stages."""
        model = load_and_preprocess_onnx_model(identity_model)
        assert isinstance(model, onnx.ModelProto)

        ir = build_model_ir(model)
        assert len(ir.layers) == 1

    def test_build_stage_handles_multiple_layers(self, mlp_model):
        """Test build stage correctly structures multi-layer models."""
        model = load_and_preprocess_onnx_model(mlp_model)
        ir = build_model_ir(model)

        assert len(ir.layers) == 3
        assert isinstance(ir.input_names, list)
        assert len(ir.input_names) > 0
        assert isinstance(ir.output_names, list)
        assert len(ir.output_names) > 0

    def test_normalize_opset_affects_build(self, linear_model):
        """Test that normalize opset version is preserved in IR."""
        model = load_and_preprocess_onnx_model(linear_model, target_opset=20)
        ir = build_model_ir(model)

        assert len(ir.layers) == 1


class TestBuildProperties:
    """Test that build stage preserves model properties."""

    def test_ir_preserves_model_properties(self, linear_model):
        """Test that IR preserves essential model properties."""
        model = load_and_preprocess_onnx_model(linear_model)
        ir = build_model_ir(model)

        assert ir.input_names == ["X"]
        assert ir.output_names == ["Y"]
        assert len(ir.layers) == 1

    def test_ir_preserves_initializers_for_multiple_layers(self, mlp_model):
        """Test that IR preserves initializers across multiple layers."""
        model = load_and_preprocess_onnx_model(mlp_model)
        ir = build_model_ir(model)

        # MLP should have parameters for 3 layers (2 Gemm + 1 for ReLU)
        assert isinstance(ir.initializers, dict)
        # Should have multiple initializers for multi-layer model
        assert len(ir.initializers) > 0


class TestPipelineErrorPropagation:
    """Test error handling across pipeline stages."""

    def test_normalize_error_blocks_pipeline(self, tmp_path):
        """Test that normalize errors prevent build from running."""
        nonexistent = tmp_path / "nonexistent.onnx"
        with pytest.raises(FileNotFoundError, match=r"No such file"):
            load_and_preprocess_onnx_model(str(nonexistent))

    def test_build_error_from_invalid_ir(self):
        """Test that build errors are raised for invalid input."""
        # Passing None to build_model_ir should raise AttributeError
        with pytest.raises((AttributeError, TypeError)):
            build_model_ir(None)

    @pytest.mark.parametrize("existing_outputs", [False, True])
    def test_serialization_failure_leaves_no_partial_outputs(
        self, tmp_path, monkeypatch, existing_outputs
    ):
        """Keep the published artifact pair unchanged when serialization fails."""
        python_path = tmp_path / "model.py"
        state_dict_path = tmp_path / "model.pth"
        if existing_outputs:
            python_path.write_text("existing code", encoding="utf-8")
            state_dict_path.write_bytes(b"existing state")

        def fail_save(*_args, **_kwargs):
            raise OSError("serialization failed")

        monkeypatch.setattr("torchonnx._torchonnx.torch.save", fail_save)

        with pytest.raises(OSError, match="serialization failed"):
            _write_conversion_outputs("new code", {}, python_path, state_dict_path)

        assert python_path.exists() is existing_outputs
        assert state_dict_path.exists() is existing_outputs
        if existing_outputs:
            assert python_path.read_text(encoding="utf-8") == "existing code"
            assert state_dict_path.read_bytes() == b"existing state"
        assert set(tmp_path.iterdir()) == (
            {python_path, state_dict_path} if existing_outputs else set()
        )

    @pytest.mark.parametrize("existing_outputs", [False, True])
    def test_second_publish_failure_restores_artifact_pair(
        self, tmp_path, monkeypatch, existing_outputs
    ):
        """A failed second replace cannot expose artifacts from two generations."""
        python_path = tmp_path / "model.py"
        state_dict_path = tmp_path / "model.pth"
        if existing_outputs:
            python_path.write_text("existing code", encoding="utf-8")
            state_dict_path.write_bytes(b"existing state")
        real_replace = Path.replace

        def fail_python_publish(source, destination):
            if source.name.startswith(".model.py.") and source.suffix == ".tmp":
                raise OSError("second publish failed")
            return real_replace(source, destination)

        monkeypatch.setattr(Path, "replace", fail_python_publish)

        with pytest.raises(OSError, match="second publish failed"):
            _write_conversion_outputs("new code", {}, python_path, state_dict_path)

        assert python_path.exists() is existing_outputs
        assert state_dict_path.exists() is existing_outputs
        if existing_outputs:
            assert python_path.read_text(encoding="utf-8") == "existing code"
            assert state_dict_path.read_bytes() == b"existing state"
        assert set(tmp_path.iterdir()) == (
            {python_path, state_dict_path} if existing_outputs else set()
        )

    def test_alias_paths_cannot_publish_one_file_as_two_artifacts(self, tmp_path):
        """Lexically distinct aliases of one path fail before serialization."""
        python_path = tmp_path / "model.out"
        alias_parent = tmp_path / "sub"
        alias_parent.mkdir()
        state_dict_path = alias_parent / ".." / "model.out"

        with pytest.raises(ValueError, match="must use different paths"):
            _write_conversion_outputs("generated code", {}, python_path, state_dict_path)

        assert not python_path.exists()
        assert set(tmp_path.iterdir()) == {alias_parent}

    def test_casefolded_paths_cannot_publish_one_file_as_two_artifacts(self, tmp_path):
        """Case-insensitive filesystems cannot collapse the two public artifacts."""
        python_path = tmp_path / "model.OUT"
        state_dict_path = tmp_path / "model.out"

        with pytest.raises(ValueError, match="must use different paths"):
            _write_conversion_outputs("generated code", {}, python_path, state_dict_path)

        assert not python_path.exists()
        assert not state_dict_path.exists()
        assert not tuple(tmp_path.iterdir())

    def test_existing_cross_process_lock_fails_before_staging(self, tmp_path):
        """A competing writer cannot create a mixed-generation artifact pair."""
        python_path = tmp_path / "model.py"
        state_dict_path = tmp_path / "model.pth"
        python_path.write_text("existing code", encoding="utf-8")
        state_dict_path.write_bytes(b"existing state")
        lock_path = _lock_path_for_output(python_path)
        lock_path.touch(exist_ok=False)

        with pytest.raises(RuntimeError, match="locked by another conversion"):
            _write_conversion_outputs("new code", {}, python_path, state_dict_path)

        assert python_path.read_text(encoding="utf-8") == "existing code"
        assert state_dict_path.read_bytes() == b"existing state"
        assert set(tmp_path.iterdir()) == {python_path, state_dict_path, lock_path}

    def test_output_locks_are_removed_after_success(self, tmp_path):
        """Successful publication leaves only the two requested artifacts."""
        python_path = tmp_path / "model.py"
        state_dict_path = tmp_path / "model.pth"

        _write_conversion_outputs("generated code", {}, python_path, state_dict_path)

        assert set(tmp_path.iterdir()) == {python_path, state_dict_path}


class TestConvertAPI:
    """Test the main convert() API end-to-end."""

    def test_convert_linear_model_full_pipeline(self, linear_model, tmp_path):
        """Test complete convert() pipeline with linear model."""
        converter = TorchONNX()
        output_py = tmp_path / "linear_converted.py"
        output_pth = tmp_path / "linear_converted.pth"

        result = converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        assert output_py.exists()
        assert output_pth.exists()
        assert result == ConversionResult("Linear", output_py, output_pth)
        assert output_py.stat().st_size > 0
        assert output_pth.stat().st_size > 0

    def test_convert_model_normalizes_attribute_form_pad(self, tmp_path):
        """The in-memory API canonicalizes old-opset Pad before codegen."""
        input_info = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 2])
        output_info = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 4])
        pad = onnx.helper.make_node(
            "Pad",
            ["X"],
            ["Y"],
            mode="constant",
            pads=[0, 1, 0, 1],
            value=0.0,
        )
        model = onnx.helper.make_model(
            onnx.helper.make_graph([pad], "attribute_pad", [input_info], [output_info]),
            opset_imports=[onnx.helper.make_opsetid("", 10)],
        )
        output_py = tmp_path / "attribute_pad.py"
        output_pth = tmp_path / "attribute_pad.pth"

        result = TorchONNX().convert_model(
            model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
            source_label="attribute_pad",
        )

        spec = importlib.util.spec_from_file_location("attribute_pad", output_py)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        generated = module.AttributePad()
        generated.load_state_dict(torch.load(output_pth, weights_only=True))

        actual = generated(torch.tensor([[1.0, 2.0]])).detach()
        torch.testing.assert_close(actual, torch.tensor([[0.0, 1.0, 2.0, 0.0]]))
        assert model.opset_import[0].version == 10
        assert len(model.graph.node[0].input) == 1
        assert result == ConversionResult("AttributePad", output_py, output_pth)

    def test_convert_model_can_use_existing_shape_metadata(
        self, linear_model, tmp_path, monkeypatch
    ):
        """Qualified in-memory graphs can bypass unsafe native re-inference."""
        import torchonnx._torchonnx as implementation

        model = onnx.load(linear_model)
        observed: dict[str, bool] = {}
        original = implementation.preprocess_onnx_model

        def record_inference_flag(model, **kwargs):
            observed["infer_shapes"] = kwargs["infer_shapes"]
            return original(model, **kwargs)

        monkeypatch.setattr(implementation, "preprocess_onnx_model", record_inference_flag)
        output_py = tmp_path / "existing_shapes.py"
        output_pth = tmp_path / "existing_shapes.pth"

        TorchONNX().convert_model(
            model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
            source_label="existing_shapes",
            infer_shapes=False,
        )

        assert observed == {"infer_shapes": False}
        assert output_py.is_file()
        assert output_pth.is_file()

    def test_convert_returns_valid_code_and_state_dict(self, linear_model, tmp_path):
        """Verify convert() output format is valid."""
        converter = TorchONNX()
        output_py = tmp_path / "linear.py"
        output_pth = tmp_path / "linear.pth"

        converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        # Verify Python code is valid
        code = output_py.read_text()
        assert "class " in code
        assert "def forward" in code
        assert "torch" in code

        # Verify state dict is valid
        state_dict = torch.load(output_pth)
        assert isinstance(state_dict, dict)

    def test_convert_with_module_name_option(self, linear_model, tmp_path):
        """Test convert() with custom module name via benchmark_name."""
        converter = TorchONNX()
        output_py = tmp_path / "test.py"
        output_pth = tmp_path / "test.pth"

        converter.convert(
            linear_model,
            benchmark_name="MyModel",
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        code = output_py.read_text()
        # Module name should include benchmark_name (CamelCased)
        assert "mymodel" in code.lower()
        assert output_py.exists()

    def test_convert_with_vmap_mode_enabled(self, linear_model, tmp_path):
        """Test convert() with vmap mode enabled."""
        converter = TorchONNX()
        output_py = tmp_path / "vmap.py"
        output_pth = tmp_path / "vmap.pth"

        converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
            vmap_mode=True,
        )

        code = output_py.read_text()
        assert output_py.exists()
        # Verify code is generated (linear model may not have visible vmap differences)
        assert "class " in code
        assert "def forward" in code

    def test_convert_with_vmap_mode_disabled(self, linear_model, tmp_path):
        """Test convert() with vmap mode disabled."""
        converter = TorchONNX()
        output_py = tmp_path / "no_vmap.py"
        output_pth = tmp_path / "no_vmap.pth"

        converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
            vmap_mode=False,
        )

        code = output_py.read_text()
        assert output_py.exists()
        # Non-vmap mode should use nn.Module layers
        assert "self." in code

    def test_convert_code_is_executable(self, linear_model, tmp_path):
        """Verify generated code can be imported and instantiated."""
        converter = TorchONNX()
        output_py = tmp_path / "executable.py"
        output_pth = tmp_path / "executable.pth"

        converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        # Load the generated module
        spec = importlib.util.spec_from_file_location("generated_module", output_py)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]

        # Get the class (should be the only class in the module)
        classes = [
            getattr(module, name)
            for name in dir(module)
            if not name.startswith("_") and isinstance(getattr(module, name), type)
        ]
        assert len(classes) > 0, "No classes found in generated module"

        # Instantiate the class
        model_class = classes[0]
        model_instance = model_class()
        assert isinstance(model_instance, torch.nn.Module)

    def test_convert_numerical_accuracy(self, linear_model, tmp_path):
        """Compare numerical outputs between ONNX and generated PyTorch."""
        converter = TorchONNX()
        output_py = tmp_path / "numeric.py"
        output_pth = tmp_path / "numeric.pth"

        converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        # Load generated module
        spec = importlib.util.spec_from_file_location("gen_module", output_py)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]

        # Instantiate and load state dict
        classes = [
            getattr(module, name)
            for name in dir(module)
            if not name.startswith("_") and isinstance(getattr(module, name), type)
        ]
        model = classes[0]()
        model.load_state_dict(torch.load(output_pth))
        model.eval()

        # Get input shape from ONNX model
        onnx_model = onnx.load(linear_model)
        input_shape = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
        # Create test input with correct shape
        test_input = torch.randn(*input_shape, dtype=torch.float32)

        # ONNX inference
        onnx_session = ort.InferenceSession(linear_model)
        onnx_output = onnx_session.run(None, {"X": test_input.numpy()})[0]

        # PyTorch inference
        with torch.no_grad():
            torch_output = model(test_input).numpy()

        # Compare outputs (allow some numerical tolerance)
        np.testing.assert_allclose(onnx_output, torch_output, rtol=1e-4, atol=1e-5)

    def test_convert_state_dict_compatibility(self, linear_model, tmp_path):
        """Verify state dict is compatible with generated module."""
        converter = TorchONNX()
        output_py = tmp_path / "stdict.py"
        output_pth = tmp_path / "stdict.pth"

        converter.convert(
            linear_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        # Load generated module
        spec = importlib.util.spec_from_file_location("stdict_module", output_py)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]

        # Instantiate model
        classes = [
            getattr(module, name)
            for name in dir(module)
            if not name.startswith("_") and isinstance(getattr(module, name), type)
        ]
        model = classes[0]()

        # Load state dict
        state_dict = torch.load(output_pth)
        model.load_state_dict(state_dict)

        # Verify all parameters were loaded
        assert len(model.state_dict()) > 0

    def test_convert_with_mlp_model(self, mlp_model, tmp_path):
        """Test convert() with multi-layer MLP model."""
        converter = TorchONNX()
        output_py = tmp_path / "mlp.py"
        output_pth = tmp_path / "mlp.pth"

        converter.convert(
            mlp_model,
            target_py_path=str(output_py),
            target_pth_path=str(output_pth),
        )

        code = output_py.read_text()
        assert output_py.exists()
        assert output_pth.exists()
        assert "class " in code
        assert "def forward" in code

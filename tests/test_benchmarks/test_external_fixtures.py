"""Exercise fixture publication using only synthetic local inputs."""

__docformat__ = "restructuredtext"

from pathlib import Path

import numpy as np
import onnx
import pytest

from tests.test_benchmarks import build_test_data as builder
from tests.test_benchmarks import test_vmap_mode
from tests.test_benchmarks.analyze_model_nodes import _run_onnx_with_intermediates
from tests.test_benchmarks.benchmark_utils import get_model_data_path
from tests.test_benchmarks.test_torchonnx import convert_model
from tests.test_benchmarks.test_vmap_mode import _load_test_data, convert_model_vmap
from tests.test_benchmarks.update_baselines import update_benchmark
from tests.test_benchmarks.utils import load_test_inputs


def _make_corpus(root: Path) -> list[Path]:
    category = root / "demo"
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 1])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1])],
    )
    models = []
    for name in ("a", "b"):
        path = category / "onnx" / name / "same.onnx"
        path.parent.mkdir(parents=True)
        onnx.save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10),
            path,
        )
        models.append(path)
    (category / "case.vnnlib").write_text(
        "(declare-const X_0 Real)\n(declare-const Y_0 Real)\n"
        "(assert (>= X_0 -1.0))\n(assert (<= X_0 1.0))\n(assert (<= Y_0 0.0))\n"
    )
    (category / "instances.csv").write_text(
        "onnx/a/same.onnx,case.vnnlib,5\nonnx/b/same.onnx,case.vnnlib,5\n"
    )
    return models


def test_generated_fixtures_preserve_nested_names_and_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "inputs"
    models = _make_corpus(source)
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    output = tmp_path / "fixtures"
    monkeypatch.setenv("VNNCOMP_EXPANDED_ROOT", str(source))
    assert builder.build_test_data(None, output) == 2
    assert before == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setenv("TORCHONNX_TEST_DATA_ROOT", str(output))
    for folder, model in zip(("a", "b"), models, strict=True):
        fixture = get_model_data_path(model, source)
        assert fixture == output / "demo" / folder / "same.npz"
        inputs = load_test_inputs(str(model))
        assert len(inputs) == 5
        np.testing.assert_array_equal(inputs, _load_test_data(fixture))
        with np.load(fixture, allow_pickle=True) as stored:
            case = stored["generated"].item()["lower"]
            np.testing.assert_array_equal(case["outputs"], np.maximum(np.asarray(inputs), 0))
    with pytest.raises(FileExistsError):
        builder.build_test_data(source, output)
    monkeypatch.setenv("TORCHONNX_TEST_DATA_ROOT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="missing configured"):
        get_model_data_path(models[0], source)


def test_invalid_input_and_interrupted_build_leave_no_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    models = _make_corpus(source)
    output = tmp_path / "fixtures"
    alias = tmp_path / "link"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="protected"):
        builder.build_test_data(source, alias / "bad")
    assert not (source / "bad").exists()
    calls = []

    def incomplete(model, *args):
        calls.append(model)
        if len(calls) == 2:
            raise OSError("interrupted")
        (args[-1] / "same.npz").touch()
        return True

    monkeypatch.setattr(builder, "generate_test_data", incomplete)
    with pytest.raises(OSError, match="interrupted"):
        builder.build_test_data(source, output)
    assert calls == models
    assert not output.exists()
    assert not list(tmp_path.glob(".*-data-*"))
    outside = tmp_path / "unrelated"
    outside.write_bytes(b"protected")
    (source / "demo" / "escape.onnx").symlink_to(outside)
    for name in ("../unrelated", str(outside), "escape.onnx"):
        (source / "demo/instances.csv").write_text(f"{name},case.vnnlib,5\n")
        with pytest.raises(ValueError, match="benchmark member"):
            builder.build_test_data(source, output)
        assert not output.exists()
    assert outside.read_bytes() == b"protected"


@pytest.mark.parametrize("fail", [False, True])
def test_inspection_preserves_neighbor_on_success_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    model = _make_corpus(tmp_path / "corpus")[0]
    original = model.parent / "temp_intermediate.onnx"
    original.write_bytes(b"preserve")
    paths = []
    save = onnx.save

    def save_intermediate(graph, destination):
        paths.append(Path(destination))
        save(graph, destination)
        if fail:
            raise OSError("simulated write error")

    monkeypatch.setattr(onnx, "save", save_intermediate)
    data = np.array([[1]], dtype=np.float32)
    outputs = _run_onnx_with_intermediates(str(model), onnx.load(model), [], data)
    np.testing.assert_array_equal(outputs["y"], data)
    assert original.read_bytes() == b"preserve"
    assert len(paths) == 1
    assert paths[0].parent != model.parent
    assert not paths[0].parent.exists()


def test_nested_conversion_and_review_preserve_unrelated_baselines(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    models = _make_corpus(corpus)
    output = tmp_path / "candidates"
    vmap = tmp_path / "vmap"
    baseline = tmp_path / "review"
    (baseline / "demo").mkdir(parents=True)
    keep = baseline / "demo/keep.py"
    keep.write_text("untouched")
    for model in models:
        assert convert_model(model, output, corpus)["success"]
        assert convert_model_vmap(model, vmap, corpus)["success"]
        with pytest.raises(ValueError, match="unsafe"):
            convert_model(model, corpus, corpus)
        with pytest.raises(ValueError, match="occupied"):
            convert_model(model, output, corpus)
    assert update_benchmark("demo", output, baseline, dry_run=True) == (1, 1)
    assert list((baseline / "demo").iterdir()) == [keep]
    assert update_benchmark("demo", output, baseline) == (1, 1)
    for folder in ("a", "b"):
        for ext in (".py", ".pth"):
            relative = Path("demo") / folder / ("same" + ext)
            assert (baseline / relative).read_bytes() == (output / relative).read_bytes()
            assert (vmap / "demo/onnx" / folder / ("same" + ext)).is_file()
    assert keep.read_text() == "untouched"


def test_vmap_comparison_uses_private_models_and_external_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    models = _make_corpus(corpus)
    fixtures = tmp_path / "fixtures"
    assert builder.build_test_data(corpus, fixtures) == 2
    monkeypatch.setenv("TORCHONNX_TEST_DATA_ROOT", str(fixtures))
    for model, dtype in zip(models, ("float32", "float64"), strict=True):
        test_vmap_mode.test_verify_vmap_vs_standard(model, dtype, "cpu", tmp_path / "vmap", corpus)

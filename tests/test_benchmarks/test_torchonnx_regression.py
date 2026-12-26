"""Regression testing for torchonnx conversions against baselines.

This module provides regression tests that verify converted models match stored baselines.
To update baselines, run update_baselines.py after converting models with test_torchonnx.py.
"""

__docformat__ = "restructuredtext"

from pathlib import Path

import pytest
import torch

from tests.test_benchmarks.benchmark_utils import find_benchmarks, find_models
from tests.test_benchmarks.test_torchonnx import convert_model


def get_benchmark_models():
    """Collect all models from vnncomp2024 benchmarks.

    :return: List of model paths for parametrized testing, or pytest.skip marker if empty
    """
    benchmarks_dir = Path(__file__).parent / "vnncomp_benchmarks"
    benchmarks = find_benchmarks(str(benchmarks_dir))
    models = find_models(benchmarks, max_per_benchmark=20)
    model_list = [str(m) for m in models]

    # Return a skip marker if no models found (prevents pytest collection error)
    if not model_list:
        return [None]  # Will trigger assertion in test: Benchmark data not available
    return model_list


@pytest.mark.parametrize("model_path", get_benchmark_models())
def test_conversion_baseline_exists(model_path, baselines_dir):
    """Verify baseline model exists for conversion test.

    :param model_path: Path to ONNX model file.
    :param baselines_dir: Directory containing baseline models.
    """
    assert model_path is not None, "Benchmark data not available (run build_benchmarks.py)"
    model_path_obj = Path(model_path)
    # Corpus layout is .../<benchmark>/onnx/<model>.onnx; the benchmark
    # name is the grandparent, not the parent (which is always "onnx").
    benchmark_name = model_path_obj.parent.parent.name
    model_name = model_path_obj.stem

    # Expected paths
    baseline_py = baselines_dir / benchmark_name / f"{model_name}.py"
    baseline_pth = baselines_dir / benchmark_name / f"{model_name}.pth"

    assert baseline_py.exists(), f"No baseline for {benchmark_name}/{model_name}"
    assert baseline_pth.exists(), f"No baseline for {benchmark_name}/{model_name}"


@pytest.mark.parametrize("model_path", get_benchmark_models())
def test_conversion_results_match_baseline(model_path, baselines_dir, tmp_path, benchmarks_root):
    """Verify converted model files match baseline versions.

    Compares a fresh conversion with both committed reference files.

    :param model_path: Path to ONNX model file.

    :param baselines_dir: Directory containing baseline models.

    :param tmp_path: Private conversion output.
    :param benchmarks_root: Source location.

    """
    model_path_obj = Path(model_path)
    # Corpus layout is .../<benchmark>/onnx/<model>.onnx; the benchmark
    # name is the grandparent, not the parent (which is always "onnx").
    benchmark_name = model_path_obj.parent.parent.name
    model_name = model_path_obj.stem

    # Expected paths
    baseline_py = baselines_dir / benchmark_name / f"{model_name}.py"
    baseline_pth = baselines_dir / benchmark_name / f"{model_name}.pth"
    results_py = tmp_path / benchmark_name / f"{model_name}.py"
    results_pth = tmp_path / benchmark_name / f"{model_name}.pth"

    assert baseline_py.exists(), f"No baseline for {benchmark_name}/{model_name}"
    assert baseline_pth.exists(), f"No baseline for {benchmark_name}/{model_name}"

    result = convert_model(model_path_obj, tmp_path, benchmarks_root)
    assert result["success"], result["error"]
    assert results_py.is_file()
    assert results_pth.is_file()

    assert baseline_py.read_bytes() == results_py.read_bytes()
    # torch.save embeds the random staging filename as the archive root.
    # Compare every key, dtype, shape and value after unpacking.
    expected = torch.load(baseline_pth, map_location="cpu", weights_only=True)
    actual = torch.load(results_pth, map_location="cpu", weights_only=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=True)

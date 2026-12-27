"""Parametrized tests for all vnncomp2024 benchmarks."""

__docformat__ = "restructuredtext"


import pytest

from tests.test_benchmarks.build_benchmarks import get_benchmarks_root

VNNCOMP2024_BENCHMARKS = [
    "acasxu_2023",
]


@pytest.mark.parametrize("benchmark_name", VNNCOMP2024_BENCHMARKS)
def test_benchmark_directory_exists(benchmark_name: str) -> None:
    """Test that each benchmark directory exists in the expanded corpus."""
    benchmarks_dir = get_benchmarks_root()
    benchmark_path = benchmarks_dir / benchmark_name

    assert benchmarks_dir.exists(), "Set VNNCOMP_EXPANDED_ROOT to an expanded corpus"
    assert benchmark_path.exists(), f"Benchmark {benchmark_name} not found"
    assert benchmark_path.is_dir(), f"Benchmark {benchmark_name} is not a directory"


@pytest.mark.parametrize("benchmark_name", VNNCOMP2024_BENCHMARKS)
def test_benchmark_has_instances_csv(benchmark_name: str) -> None:
    """Test that each benchmark has instances.csv."""
    instances_csv = get_benchmarks_root() / benchmark_name / "instances.csv"
    assert instances_csv.exists(), f"instances.csv not found for {benchmark_name}"

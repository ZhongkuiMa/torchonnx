"""Pytest configuration and fixtures for torchonnx benchmark tests."""

__docformat__ = "restructuredtext"

from pathlib import Path

import pytest

from tests.test_benchmarks.benchmark_utils import check_destination
from tests.test_benchmarks.build_benchmarks import get_benchmarks_root


@pytest.fixture(scope="session")
def benchmarks_root():
    """Root directory for vnncomp2024 benchmarks.

    :return: Path to benchmarks root directory
    """
    return get_benchmarks_root()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Allow exporting conversion candidates independently of verification."""
    parser.addoption("--torchonnx-output", type=Path, help="Fresh external candidate directory")


@pytest.fixture(scope="session")
def candidates(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Keep candidates private unless a separate output directory is supplied."""
    chosen = request.config.getoption("--torchonnx-output")
    if chosen is None:
        return tmp_path_factory.mktemp("torchonnx-candidates")
    root = check_destination(chosen, get_benchmarks_root())
    root.mkdir(parents=True, mode=0o700)
    return root


@pytest.fixture
def output_dir_baselines(tmp_path: Path) -> Path:
    """Keep standard verification independent of previous conversions."""
    return tmp_path / "converted"


@pytest.fixture
def output_dir_vmap(tmp_path: Path) -> Path:
    """Keep each vmap check independent of previous conversions."""
    return tmp_path / "vmap"


@pytest.fixture(scope="session")
def baselines_dir() -> Path:
    """Locate committed baselines without creating missing directories."""
    return Path(__file__).parent / "baselines"


@pytest.fixture(scope="session")
def max_per_benchmark():
    """Maximum models per benchmark to test.

    :return: Maximum model count per benchmark
    """
    return 20


def pytest_configure(config):
    """Register custom pytest markers."""
    config.addinivalue_line(
        "markers", "benchmark: mark test as benchmark (slow, run with: pytest -m benchmark)"
    )


def pytest_collection_modifyitems(config, items):
    """Skip benchmark-dependent tests if data is missing or parameters are empty."""
    benchmarks_path = get_benchmarks_root()
    has_benchmark_dirs = bool(list(benchmarks_path.glob("*/instances.csv")))

    if not has_benchmark_dirs:
        skip_marker = pytest.mark.skip(
            reason="Benchmark data not available (run build_benchmarks.py)"
        )
        for item in items:
            # Skip all benchmark-dependent tests
            if "test_vnncomp_benchmarks" in str(item.fspath) or (
                "model_path" in item.fixturenames
                or ("dtype" in item.fixturenames and "device" in item.fixturenames)
            ):
                item.add_marker(skip_marker)

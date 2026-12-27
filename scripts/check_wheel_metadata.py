"""Build a wheel and verify TorchONNX's published dependency boundary."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_SHAPEONNX_REPOSITORY = "git+https://github.com/ZhongkuiMa/shapeonnx.git"
_SHAPEONNX_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|v[0-9]{4}\.(?:[1-9]|1[0-2])\.[0-9]+)")
_ONNXRUNTIME_SPECIFIER = "==1.32.0"


def _build_wheel(project_root: Path, output_dir: Path) -> Path:
    """Build and return the only wheel produced in ``output_dir``."""
    source_dir = output_dir / "source"
    source_dir.mkdir()
    for filename in ("LICENSE", "README.md", "pyproject.toml"):
        shutil.copy2(project_root / filename, source_dir / filename)
    shutil.copytree(project_root / "src", source_dir / "src")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(output_dir),
        ],
        cwd=source_dir,
        env=dict(
            os.environ,
            TMPDIR=str(output_dir),
            TMP=str(output_dir),
            TEMP=str(output_dir),
            PYTHONDONTWRITEBYTECODE="1",
        ),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Wheel build failed:\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    wheels = tuple(output_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one wheel, found {len(wheels)}")
    return wheels[0]


def _read_metadata(wheel_path: Path):
    """Parse the wheel's unique METADATA payload."""
    with zipfile.ZipFile(wheel_path) as wheel:
        metadata_names = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise RuntimeError(f"Expected one METADATA file, found {len(metadata_names)}")
        return BytesParser().parsebytes(wheel.read(metadata_names[0]))


def _enabled_for(requirement: Requirement, extra: str) -> bool:
    """Return whether a requirement applies to the selected extra."""
    if requirement.marker is None:
        return True
    environment = default_environment()
    environment["extra"] = extra
    return requirement.marker.evaluate(environment)


def _requirements_named(requirements: list[Requirement], name: str) -> list[Requirement]:
    """Select requirements by normalized distribution name."""
    normalized_name = canonicalize_name(name)
    return [
        requirement
        for requirement in requirements
        if canonicalize_name(requirement.name) == normalized_name
    ]


def _read_shapeonnx_pin(project_root: Path) -> str:
    """Read the exact ShapeONNX pin shared by both optional dependency groups."""
    with (project_root / "pyproject.toml").open("rb") as source:
        optional = tomllib.load(source)["project"]["optional-dependencies"]

    urls = set()
    for extra in ("shapeonnx", "dev"):
        requirements = [Requirement(value) for value in optional[extra]]
        matches = _requirements_named(requirements, "shapeonnx")
        if len(matches) != 1 or matches[0].url is None:
            raise ValueError(f"pyproject.toml must declare one ShapeONNX VCS pin in [{extra}]")
        url = matches[0].url
        repository, _, revision = url.rpartition("@")
        if repository != _SHAPEONNX_REPOSITORY or not _SHAPEONNX_REVISION.fullmatch(revision):
            raise ValueError(f"invalid ShapeONNX pin in [{extra}]: {url!r}")
        urls.add(url)
    if len(urls) != 1:
        raise ValueError(
            "pyproject.toml ShapeONNX pins differ between the shapeonnx and dev extras"
        )
    return urls.pop()


def _assert_optional_dependency_contract(wheel_path: Path, shapeonnx_pin: str) -> None:
    """Reject metadata that leaks test or optional providers into core installs."""
    metadata = _read_metadata(wheel_path)
    extras = set(metadata.get_all("Provides-Extra", []))
    if extras != {"dev", "shapeonnx"}:
        raise AssertionError(f"Unexpected extras: {sorted(extras)}")

    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    onnxruntime = _requirements_named(requirements, "onnxruntime")
    shapeonnx = _requirements_named(requirements, "shapeonnx")

    if not onnxruntime or any(_enabled_for(requirement, "") for requirement in onnxruntime):
        raise AssertionError("onnxruntime must be test-only, never a core requirement")
    if not any(_enabled_for(requirement, "dev") for requirement in onnxruntime):
        raise AssertionError("the dev extra must install onnxruntime")
    if {str(requirement.specifier) for requirement in onnxruntime} != {_ONNXRUNTIME_SPECIFIER}:
        raise AssertionError("onnxruntime must remain exactly pinned in publication metadata")

    if not shapeonnx or any(_enabled_for(requirement, "") for requirement in shapeonnx):
        raise AssertionError("shapeonnx must be optional, never a core requirement")
    if not any(_enabled_for(requirement, "shapeonnx") for requirement in shapeonnx):
        raise AssertionError("the shapeonnx extra must install shapeonnx")
    if not any(_enabled_for(requirement, "dev") for requirement in shapeonnx):
        raise AssertionError("the dev extra must exercise shapeonnx integration")
    if {requirement.url for requirement in shapeonnx} != {shapeonnx_pin}:
        raise AssertionError(f"wheel ShapeONNX pin must match pyproject.toml: {shapeonnx_pin!r}")


def main() -> None:
    """Build the local project and check the resulting publication metadata."""
    project_root = Path(__file__).resolve().parents[1]
    shapeonnx_pin = _read_shapeonnx_pin(project_root)
    workspace = project_root.parent
    if (workspace / ".gitmodules").is_file():
        workspace = workspace.parent
    home = Path(os.environ.get("POVA_SCRATCH_ROOT") or workspace / ".pova").expanduser()
    work = Path(os.environ.get("POVA_WORK_ROOT") or home / "work").expanduser() / "torchonnx"
    if not work.is_absolute() or work.resolve() != work or work.is_relative_to(project_root):
        raise ValueError(f"invalid wheel scratch: {work}")
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wheel-", dir=work) as directory:
        wheel_path = _build_wheel(project_root, Path(directory))
        _assert_optional_dependency_contract(wheel_path, shapeonnx_pin)
    print("TorchONNX wheel dependency contract passed")


if __name__ == "__main__":
    main()

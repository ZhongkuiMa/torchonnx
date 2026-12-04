"""High-level ONNX-to-PyTorch conversion pipeline."""

__docformat__ = "restructuredtext"
__all__ = ["ConversionResult", "TorchONNX"]

import logging
import os
import tempfile
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import onnx
import torch

from torchonnx._analyze import build_semantic_ir
from torchonnx._build import build_model_ir
from torchonnx._generate import generate_pytorch_module, to_camel_case
from torchonnx._normalize import load_and_preprocess_onnx_model, preprocess_onnx_model
from torchonnx._simplify import add_file_header, format_code, optimize_generated_code

_logger = logging.getLogger(__name__)


def _publication_path_key(path: Path) -> str:
    """Return a conservative cross-platform identity key for an output path."""
    resolved = str(path.resolve(strict=False))
    return unicodedata.normalize("NFC", resolved).casefold()


def _lock_path_for_output(path: Path) -> Path:
    """Return a canonical sidecar lock shared by aliases of one target."""
    resolved = path.resolve(strict=False)
    digest = sha256(_publication_path_key(path).encode()).hexdigest()[:20]
    return resolved.parent / f".torchonnx-{digest}.lock"


@contextmanager
def _acquire_output_locks(paths: tuple[Path, ...]) -> Iterator[None]:
    """Acquire fail-fast cross-process locks in deterministic path order."""
    lock_paths = sorted({_lock_path_for_output(path) for path in paths}, key=str)
    acquired: list[Path] = []
    try:
        for lock_path in lock_paths:
            try:
                descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError as exc:
                raise RuntimeError(
                    f"Output artifact is locked by another conversion: {lock_path}"
                ) from exc
            os.close(descriptor)
            acquired.append(lock_path)
        yield
    finally:
        for lock_path in reversed(acquired):
            lock_path.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class ConversionResult:
    """Describe the generated artifacts from one conversion.

    :param class_name: Generated PyTorch module class name.
    :param python_path: Generated Python module path.
    :param state_dict_path: Generated state-dict path.
    """

    class_name: str
    python_path: Path
    state_dict_path: Path


def _enable_verbose() -> None:
    """Configure package-level logger for console output."""
    pkg_logger = logging.getLogger("torchonnx")
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.DEBUG)


def _write_conversion_outputs(
    code: str,
    state_dict: dict[str, torch.Tensor],
    python_path: Path,
    state_dict_path: Path,
) -> None:
    """Publish generated code and state only after both serialize successfully."""
    if _publication_path_key(python_path) == _publication_path_key(state_dict_path):
        raise ValueError("Python and state-dict outputs must use different paths")
    for path in (python_path, state_dict_path):
        if path.exists() and not path.is_file():
            raise IsADirectoryError(f"Output path is not a file: {path}")

    with _acquire_output_locks((python_path, state_dict_path)):
        staged_paths: list[Path] = []
        backup_paths: dict[Path, Path] = {}
        published_paths: list[Path] = []
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=python_path.parent,
                prefix=f".{python_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as python_file:
                python_file.write(code)
                staged_python_path = Path(python_file.name)
            staged_paths.append(staged_python_path)

            with tempfile.NamedTemporaryFile(
                dir=state_dict_path.parent,
                prefix=f".{state_dict_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as state_file:
                staged_state_dict_path = Path(state_file.name)
            staged_paths.append(staged_state_dict_path)
            torch.save(state_dict, staged_state_dict_path)

            for output_path in (state_dict_path, python_path):
                if not output_path.exists():
                    continue
                with tempfile.NamedTemporaryFile(
                    dir=output_path.parent,
                    prefix=f".{output_path.name}.backup-",
                    delete=False,
                ) as backup_file:
                    backup_path = Path(backup_file.name)
                backup_path.unlink()
                output_path.replace(backup_path)
                backup_paths[output_path] = backup_path

            for staged_path, output_path in (
                (staged_state_dict_path, state_dict_path),
                (staged_python_path, python_path),
            ):
                staged_path.replace(output_path)
                staged_paths.remove(staged_path)
                published_paths.append(output_path)
        except BaseException:
            for published_path in reversed(published_paths):
                published_path.unlink(missing_ok=True)
            for output_path, backup_path in reversed(tuple(backup_paths.items())):
                backup_path.replace(output_path)
                del backup_paths[output_path]
            raise
        finally:
            for staged_path in staged_paths:
                staged_path.unlink(missing_ok=True)
            for backup_path in backup_paths.values():
                backup_path.unlink(missing_ok=True)


class TorchONNX:
    """ONNX-to-PyTorch converter using a 5-stage pipeline.

    Converts ONNX models to standalone PyTorch nn.Module code by:
    normalize -> build IR -> analyze semantics -> generate code -> simplify + export.

    :param verbose: Print stage-by-stage progress.
    :param use_shapeonnx: Prefer optional ShapeONNX over ONNX's built-in shape inference.
    """

    def __init__(self, verbose: bool = False, use_shapeonnx: bool = False):
        self.verbose = verbose
        if verbose:
            _enable_verbose()
        self.use_shapeonnx = use_shapeonnx

    def convert(
        self,
        onnx_path: str,
        benchmark_name: str | None = None,
        target_py_path: str | None = None,
        target_pth_path: str | None = None,
        vmap_mode: bool = True,
    ) -> ConversionResult:
        """Convert ONNX model to PyTorch module.

        :param onnx_path: Path to input ONNX model.
        :param benchmark_name: Name of benchmark (for module naming).
        :param target_py_path: Path to save generated Python module.
        :param target_pth_path: Path to save state dict.
        :param vmap_mode: If True (default), generate vmap-compatible helper
            functions that avoid ``.item()`` calls and in-place operations,
            enabling compatibility with ``torch.vmap`` and functorch transforms.
        """
        _logger.info(f"TorchONNX: converting {onnx_path}")
        t_total = time.perf_counter()

        # Stage 1: Normalize ONNX model
        t = time.perf_counter()
        model = load_and_preprocess_onnx_model(
            onnx_path,
            target_opset=20,
            infer_shapes=True,
            check_model=True,
            use_shapeonnx=self.use_shapeonnx,
        )
        _logger.info(f"  Normalize: opset 20, shape inference ({time.perf_counter() - t:.4f}s)")

        # Stage 2: Build structural IR
        t = time.perf_counter()
        raw_ir = build_model_ir(model)
        _logger.info(f"  Build IR ({time.perf_counter() - t:.4f}s)")

        # Stage 3: Build semantic IR
        t = time.perf_counter()
        semantic_ir = build_semantic_ir(raw_ir)
        _logger.info(f"  Analyze semantics ({time.perf_counter() - t:.4f}s)")

        # Stage 4: Generate PyTorch code
        t = time.perf_counter()
        model_name = Path(onnx_path).stem
        if benchmark_name:
            module_class_name = f"{benchmark_name}_{model_name}"
        else:
            module_class_name = model_name

        # Convert to CamelCase
        camel_class_name = to_camel_case(module_class_name)

        code, state_dict = generate_pytorch_module(
            semantic_ir, camel_class_name, vmap_mode=vmap_mode
        )
        _logger.info(f"  Generate code: {camel_class_name} ({time.perf_counter() - t:.4f}s)")

        # Stage 5: Simplify generated code and filter state_dict.
        # The overloaded signature of optimize_generated_code lets the type
        # checker see the tuple return when state_dict is non-None, so the
        # destructure is direct.
        t = time.perf_counter()
        optimized_code, state_dict = optimize_generated_code(code, state_dict, enable=True)

        # Stage 5b: Apply Black-compatible formatting
        formatted_code = format_code(optimized_code)

        # Stage 5c: Add file header with metadata
        final_code = add_file_header(formatted_code, camel_class_name, onnx_path)

        # Save outputs
        onnx_file = Path(onnx_path)
        python_path = (
            Path(target_py_path) if target_py_path is not None else onnx_file.with_suffix(".py")
        )
        state_dict_path = (
            Path(target_pth_path) if target_pth_path is not None else onnx_file.with_suffix(".pth")
        )

        _write_conversion_outputs(final_code, state_dict, python_path, state_dict_path)
        _logger.info(f"  Simplify + export ({time.perf_counter() - t:.4f}s)")
        _logger.info(f"  Output: {python_path}")
        _logger.info(f"  State dict: {state_dict_path}")
        _logger.info(f"  Total: {time.perf_counter() - t_total:.4f}s")
        return ConversionResult(camel_class_name, python_path, state_dict_path)

    def convert_model(
        self,
        model: onnx.ModelProto,
        *,
        benchmark_name: str | None = None,
        target_py_path: str,
        target_pth_path: str,
        vmap_mode: bool = True,
        source_label: str = "from_model",
        infer_shapes: bool = True,
        has_batch_dim: bool = True,
    ) -> ConversionResult:
        """Convert a pre-loaded ModelProto to PyTorch.

        :param model: Pre-loaded ONNX model. The same canonical normalization
            used by :meth:`convert` runs before IR construction.
        :param benchmark_name: Name of benchmark (for module naming).
        :param target_py_path: Path to save generated Python module.
        :param target_pth_path: Path to save state dict.
        :param vmap_mode: If True, generate vmap-compatible helpers.
        :param source_label: Descriptive label (used for class naming and
            metadata headers instead of a file path).
        :param infer_shapes: Run native ONNX shape inference. Set to ``False``
            only for caller-qualified graphs whose existing ``value_info`` is
            authoritative, such as an ORT optimized attack graph.
        :param has_batch_dim: Whether tensor shapes include a batch dimension.
        """
        _logger.info(f"TorchONNX: converting model ({source_label})")
        t_total = time.perf_counter()
        # Stage 1: normalize the in-memory model through the same semantic
        # boundary as the file-backed path.
        t = time.perf_counter()
        model = preprocess_onnx_model(
            model,
            target_opset=20,
            infer_shapes=infer_shapes,
            check_model=True,
            use_shapeonnx=self.use_shapeonnx,
            has_batch_dim=has_batch_dim,
        )
        inference_label = "shape inference" if infer_shapes else "existing shapes"
        _logger.info(f"  Normalize: opset 20, {inference_label} ({time.perf_counter() - t:.4f}s)")

        # Stage 2: Build structural IR
        t = time.perf_counter()
        raw_ir = build_model_ir(model)
        _logger.info(f"  Build IR ({time.perf_counter() - t:.4f}s)")

        # Stage 3: Build semantic IR
        t = time.perf_counter()
        semantic_ir = build_semantic_ir(raw_ir)
        _logger.info(f"  Analyze semantics ({time.perf_counter() - t:.4f}s)")

        # Stage 4: Generate PyTorch code
        t = time.perf_counter()
        model_name = source_label
        if benchmark_name:
            module_class_name = f"{benchmark_name}_{model_name}"
        else:
            module_class_name = model_name
        camel_class_name = to_camel_case(module_class_name)
        code, state_dict = generate_pytorch_module(
            semantic_ir, camel_class_name, vmap_mode=vmap_mode
        )
        _logger.info(f"  Generate code: {camel_class_name} ({time.perf_counter() - t:.4f}s)")

        # Stage 5: Simplify, format, and save
        t = time.perf_counter()
        optimized_code, state_dict = optimize_generated_code(code, state_dict, enable=True)
        formatted_code = format_code(optimized_code)
        final_code = add_file_header(formatted_code, camel_class_name, source_label)
        python_path = Path(target_py_path)
        state_dict_path = Path(target_pth_path)
        _write_conversion_outputs(final_code, state_dict, python_path, state_dict_path)
        _logger.info(f"  Simplify + export ({time.perf_counter() - t:.4f}s)")
        _logger.info(f"  Output: {python_path}")
        _logger.info(f"  State dict: {state_dict_path}")
        _logger.info(f"  Total: {time.perf_counter() - t_total:.4f}s")
        return ConversionResult(camel_class_name, python_path, state_dict_path)

    @staticmethod
    def preprocess(
        onnx_path: str,
        target_opset: int | None = None,
        infer_shapes: bool = True,
        clear_docstrings: bool = True,
    ) -> onnx.ModelProto:
        """Load and preprocess ONNX model.

        Preprocessing steps:
        1. Load model from file
        2. Validate with ONNX checker
        3. Convert to target opset version (default: 21 for shapeonnx compatibility)
        4. Run shape inference (if enabled)
        5. Clear node docstrings (if enabled)
        6. Mark as processed by SlimONNX (if enabled)

        Recommended opset: 17-21 (tested with shapeonnx)
        Default: 21 (for shapeonnx compatibility)

        :param onnx_path: Path to ONNX model.
        :param target_opset: Target opset version (None = keep original, default = 21).
        :param infer_shapes: Run ONNX shape inference (default: True).
        :param clear_docstrings: Clear node docstrings (default: True).

        :return: Preprocessed model.
        """
        return load_and_preprocess_onnx_model(
            onnx_path,
            target_opset=target_opset,
            infer_shapes=infer_shapes,
            check_model=True,
            clear_docstrings=clear_docstrings,
        )

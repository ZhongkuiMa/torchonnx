"""ONNX-to-PyTorch model conversion framework.

.. seealso:: ``torchonnx/CONVENTIONS.md`` for code conventions.
"""

__docformat__ = "restructuredtext"
__version__ = "2026.12.0"
__all__ = [
    "BENCHMARKS_WITHOUT_BATCH_DIM",
    "ConversionResult",
    "ONNXModelInterface",
    "ONNXTensorInterface",
    "TorchONNX",
    "__version__",
    "has_batch_dim",
    "inspect_model_interface",
]

from torchonnx._interface import ONNXModelInterface, ONNXTensorInterface, inspect_model_interface
from torchonnx._presets import BENCHMARKS_WITHOUT_BATCH_DIM, has_batch_dim
from torchonnx._torchonnx import ConversionResult, TorchONNX

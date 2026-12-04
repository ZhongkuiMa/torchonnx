"""Stage 2: IR Construction.

This module builds intermediate representation (IR) from normalized ONNX models.
"""

__docformat__ = "restructuredtext"
__all__ = ["ModelIR", "NodeIR", "build_model_ir"]

from torchonnx._build.builder import build_model_ir
from torchonnx._build.types import ModelIR, NodeIR

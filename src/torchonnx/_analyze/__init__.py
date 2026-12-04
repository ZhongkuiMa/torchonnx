"""Stage 3: Semantic Analysis.

This module performs semantic analysis on raw IR to classify tensors and operators.
"""

__docformat__ = "restructuredtext"
__all__ = [
    "AbsentInputInfo",
    "ArgumentInfo",
    "ConstantInfo",
    "OperatorClass",
    "ParameterInfo",
    "SemanticLayerIR",
    "SemanticModelIR",
    "VariableInfo",
    "build_semantic_ir",
    "classify_inputs",
    "classify_outputs",
]

from torchonnx._analyze.builder import build_semantic_ir
from torchonnx._analyze.tensor_classifier import classify_inputs, classify_outputs
from torchonnx._analyze.types import (
    AbsentInputInfo,
    ArgumentInfo,
    ConstantInfo,
    OperatorClass,
    ParameterInfo,
    SemanticLayerIR,
    SemanticModelIR,
    VariableInfo,
)

# TorchONNX

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://github.com/ZhongkuiMa/torchonnx/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/ZhongkuiMa/torchonnx/actions/workflows/unit-tests.yml)
[![codecov](https://codecov.io/gh/ZhongkuiMa/torchonnx/branch/main/graph/badge.svg)](https://codecov.io/gh/ZhongkuiMa/torchonnx)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

Compile ONNX models into standalone PyTorch code (`.py` module + `.pth` state dict) with zero ONNX dependencies at inference time. Generated code supports `torch.vmap` for batched verification.

## Installation

```bash
git clone https://github.com/ZhongkuiMa/torchonnx.git
cd torchonnx
pip install -e .
```

ShapeONNX is an optional shape-inference provider. Install it only when using
`TorchONNX(use_shapeonnx=True)`; otherwise TorchONNX uses ONNX's built-in shape
inference. If the optional provider is unavailable or rejects a graph, the
converter warns and falls back to ONNX inference.

```bash
pip install -e ".[shapeonnx]"
```

Contributors install the test and tooling dependencies, including ONNX Runtime
and ShapeONNX, with `pip install -e ".[dev]"`.

**Requirements:** Python 3.14+, PyTorch, ONNX, NumPy

## Quick Start

```python
from torchonnx import TorchONNX

converter = TorchONNX(verbose=True)
result = converter.convert("model.onnx", target_py_path="model.py", target_pth_path="model.pth")
print(result.class_name, result.python_path, result.state_dict_path)
```

Load and run the generated model:

```python
import torch
from model import Model

model = Model()
model.load_state_dict(torch.load("model.pth"))
output = model(torch.randn(1, 3, 32, 32))
```

## Usage Guide

### vmap-compatible output

By default (`vmap_mode=True`), `TorchONNX` replaces in-place ops with functional equivalents and `.item()` calls with tensor-based indexing, making the generated code compatible with `torch.vmap`:

```python
model = Model()
model.load_state_dict(torch.load("model.pth"))
batch_outputs = torch.vmap(model)(torch.randn(100, 3, 32, 32))
```

Disable with `vmap_mode=False` if vmap compatibility is not needed.

### Range

Generated modules containing `Range` also import NumPy. Integer ranges use
PyTorch directly. Floating ranges accumulate on the CPU in the input dtype
to preserve per-step rounding, then transfer the result to the input device.
Use shared scalar range arguments under `torch.vmap`. Per-example lengths
require separate eager calls.

### Preprocessing

Use `TorchONNX.preprocess()` to load, validate, and normalize an ONNX model without generating code:

```python
model_proto = TorchONNX.preprocess("model.onnx", target_opset=20)
```

### Benchmark presets

`BENCHMARKS_WITHOUT_BATCH_DIM` lists benchmark path components and model
filenames that lack a batch dimension. Use `has_batch_dim(onnx_path)` to check
an ONNX model path:

```python
from torchonnx import BENCHMARKS_WITHOUT_BATCH_DIM, has_batch_dim

has_batch = has_batch_dim("models/acasxu/model.onnx")
```

### API reference

| Symbol | Description |
|--------|-------------|
| `TorchONNX(verbose=False, use_shapeonnx=False)` | Create converter instance |
| `ConversionResult` | Immutable generated class name and artifact paths |
| `.convert(onnx_path, benchmark_name, target_py_path, target_pth_path, vmap_mode=True)` | Compile ONNX to PyTorch and return `ConversionResult` |
| `.convert_model(model, ..., target_py_path, target_pth_path, has_batch_dim=True)` | Compile an in-memory model with an explicit batch policy and return `ConversionResult` |
| `.preprocess(onnx_path, target_opset, infer_shapes, clear_docstrings)` | Load, validate, and normalize ONNX model (static method) |
| `BENCHMARKS_WITHOUT_BATCH_DIM` | Set of benchmark names without a batch dimension |
| `has_batch_dim(onnx_path)` | Return whether the model path includes a batch dimension |

## Compiler Pipeline

TorchONNX is a 5-stage compiler:

| Stage | Directory | Purpose |
|-------|-----------|---------|
| 1. Normalize | `_normalize/` | Load, validate, convert opset, infer shapes |
| 2. Build | `_build/` | Extract structural IR (`ModelIR`, `NodeIR`) from ONNX graph |
| 3. Analyze | `_analyze/` | Classify tensors, map ONNX ops to PyTorch types |
| 4. Generate | `_generate/` | Emit `__init__`, `forward()`, state dict, imports |
| 5. Simplify | `_simplify/` | Remove unused buffers, default args, format code |

## Supported Operations

| Category | Operations |
|----------|------------|
| Layers | Conv1d/2d, ConvTranspose1d/2d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, BatchNorm2d, Linear, Dropout, Upsample |
| Activations | ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, ELU, GELU |
| Functions | F.pad, F.interpolate, torch.cat, torch.gather, torch.mean/sum/min/max/argmax, torch.clamp, torch.where, torch.full, torch.arange |
| Operators | add, sub, mul, div, matmul, pow, neg, equal |
| Tensor ops | flatten, reshape, permute, squeeze, unsqueeze, expand, slice, split, cast, sign, atan, cos, sin, floor, round |
| Quantization | QuantizeLinear, DequantizeLinear (scalar and per-axis) |
| ORT fusions | BiasGelu, LayerNormalization, SimplifiedLayerNormalization, SkipLayerNormalization |

Transformer architectures are decomposed into these basic operations.

Static Conv and ConvTranspose support distinct begin and end pads, through
input padding and output cropping respectively. Floor-mode pooling supports
asymmetric pads for fixed-divisor averages and undilated, value-only maxima
whose windows intersect the input. Asymmetric ceil-mode windows, averages
excluding pads, and dynamic convolution weights remain unsupported.

Generated modules preserve ONNX forward values, shapes, and dtypes and depend
only on PyTorch at runtime. Operators without an exact pure-PyTorch conversion,
including fused QLinear kernels, are rejected instead of delegated to ONNX
Runtime or replaced with search-specific semantics.

## Project Structure

```
torchonnx/
├── src/torchonnx/
│   ├── _torchonnx.py     # TorchONNX class (main API)
│   ├── _presets.py        # Benchmark-specific settings
│   ├── _normalize/        # Stage 1: ONNX normalization
│   ├── _build/            # Stage 2: Structural IR
│   ├── _analyze/          # Stage 3: Semantic IR + type mapping
│   ├── _generate/         # Stage 4: Code generation + handlers
│   └── _simplify/         # Stage 5: Code optimization
└── tests/
    ├── test_units/       # Unit tests
    └── test_benchmarks/  # VNNCOMP 2024 benchmark validation
```

## Tests

```bash
pytest tests/ -v                              # all tests
pytest tests/test_units/test_torchonnx/ -v   # unit tests
pytest tests/test_benchmarks/ -v             # benchmark tests
```

Set VNNCOMP_EXPANDED_ROOT to the read-only root of expanded categories.
Validate the location and build optional test inputs in a new external
work directory. Use only fixtures from a trusted local run.

```bash
python tests/test_benchmarks/build_benchmarks.py
WORK=$(mktemp -d)
python tests/test_benchmarks/build_test_data.py --output-dir "$WORK/torch-data"
export TORCHONNX_TEST_DATA_ROOT="$WORK/torch-data"
```

The configured data root preserves nested model paths. Remove generated
inputs after testing. Unset the variable to read existing corpus fixtures.
Conversion candidates require a separate fresh directory. Regression tests
require reviewed pairs of Python modules and weights.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT License — see [LICENSE](LICENSE).

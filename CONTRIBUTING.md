---
type: DESCRIPTION
note: "Descriptive. Mirrors current code; update to follow code changes. < functional code."
---

> **This file IS**: contributor setup, PR workflow, and the procedure for adding new ONNX operations. **It is NOT**: architecture documentation, code conventions, or API reference.

# Contributing to TorchONNX

Shared conventions (imports, formatting, docstrings) are in the root [CONTRIBUTING.md](../CONTRIBUTING.md).
This file covers torchonnx-specific workflow only.

## Setup

From a POVA fleet checkout, activate the root-managed environment, return to the
repository root, and run `./install-editable.sh`. Do not replace its generated
hook with a bare `pre-commit install`.

For a standalone TorchONNX clone:

```bash
cd torchonnx
python -m pip install -e ".[dev]"
python -m pre_commit install
```

## Checks

```bash
python -m pre_commit run --all-files  # lint, format, type-check
python -m pytest tests/ -v            # tests
```

## Adding a New ONNX Operation

Most PRs add support for a new ONNX op. Follow this pattern:

1. **Type mapping** -- add entry to `src/torchonnx/_analyze/type_mapping/_layers.py` (if nn.Module) or `_operations.py` (if functional)
2. **Code generation handler** -- add handler function in `src/torchonnx/_generate/_handlers/_layers.py`, `_operations.py`, or `_operators.py`
3. **Register handler** -- call `register_handler("OpName", handler_fn)` in the appropriate registration function
4. **Test** -- add unit test in `tests/test_units/test_torchonnx/`
5. **Verify** -- `pytest tests/ -v -k "new_op_name"`

## Constraints

| Rule | Details |
|------|---------|
| Absolute imports only | `from torchonnx._generate._handlers._registry import ...` (no relative) |
| Frozen dataclasses | All IR types use `frozen=True` |
| vmap compatibility | Generated code must avoid `.item()` and in-place ops when `vmap_mode=True` |
| Handler registry | Every supported op needs both type mapping AND generation handler |
| ReST docstrings | `__docformat__ = "restructuredtext"` and `__all__` in every module |

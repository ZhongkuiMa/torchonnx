"""Build reference data in a new external directory from a read-only expanded corpus."""

__docformat__ = "restructuredtext"

import argparse
import shlex
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort

if __package__:
    from tests.test_benchmarks.benchmark_utils import (
        check_destination,
        find_benchmarks,
        get_model_data_path,
        read_instances_csv,
    )
    from tests.test_benchmarks.build_benchmarks import corpus_member, get_benchmarks_root
else:
    from benchmark_utils import (
        check_destination,
        find_benchmarks,
        get_model_data_path,
        read_instances_csv,
    )
    from build_benchmarks import corpus_member, get_benchmarks_root


def get_models_from_benchmarks(benchmark_dir: Path, max_models: int = 20) -> list[Path]:
    """Select distinct models in declaration order."""
    rows = read_instances_csv(benchmark_dir)
    models = dict.fromkeys(model for model, _, _ in rows)
    return [corpus_member(benchmark_dir, name) for name in list(models)[:max_models]]


def _get_model_input_info(onnx_path: Path) -> tuple[str, list[int]] | None:
    """Get model input name and expected shape.

    :param onnx_path: Path to ONNX model.

    :return: Tuple of (input_name, expected_shape) or None if invalid
    """
    try:
        model = onnx.load(str(onnx_path))
        input_names = [
            inp.name
            for inp in model.graph.input
            if not any(init.name == inp.name for init in model.graph.initializer)
        ]

        if not input_names:
            return None

        input_name = input_names[0]
        input_tensor = next((inp for inp in model.graph.input if inp.name == input_name), None)

        if not input_tensor:
            return None

        expected_shape = [
            dim.dim_value if dim.dim_value > 0 else 1
            for dim in input_tensor.type.tensor_type.shape.dim
        ]

        return input_name, expected_shape
    except AttributeError, ValueError, IndexError:
        return None


def generate_test_data(
    onnx_path: Path,
    output_dir: Path,
    num_samples: int = 5,
) -> bool:
    """Generate test data from ONNX model by running inference.

    :param onnx_path: Path to ONNX model.

    :param output_dir: Output directory for .npz file.

    :param num_samples: Number of test samples to generate.

    :return: True if successful, False otherwise
    """
    try:
        # Get model input info
        input_info = _get_model_input_info(onnx_path)
        if not input_info:
            return False

        input_name, expected_shape = input_info

        # Create ONNX Runtime session
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        inputs_list = []
        outputs_list = []

        # Generate test samples with random inputs in reasonable range
        rng = np.random.default_rng()
        for _ in range(num_samples):
            # Generate random input in [-1, 1] range
            input_array = rng.uniform(-1.0, 1.0, expected_shape).astype(np.float32)

            try:
                output = session.run(None, {input_name: input_array})
                inputs_list.append(input_array)
                outputs_list.append(output[0])
            except ValueError, RuntimeError, KeyError:
                continue

        if not inputs_list:
            return False

        # Save results in format compatible with load_test_inputs
        # Format: {vnnlib_name: {"lower": {"inputs": [...], "outputs": [...]}, ...}}
        vnnlib_name = "generated"
        results: dict[str, Any] = {
            vnnlib_name: {
                "lower": {
                    "inputs": inputs_list,
                    "outputs": outputs_list,
                }
            }
        }

        output_file = output_dir / f"{onnx_path.stem}.npz"
        with output_file.open("xb") as stream:
            np.savez_compressed(stream, **cast(dict[str, Any], results))

        return True

    except (OSError, ValueError, RuntimeError, AttributeError, KeyError) as e:
        print(f"  Error processing {onnx_path.name}: {e}")
        return False


def build_test_data(
    benchmarks_root: Path | None, output_dir: Path, max_per_benchmark: int = 20
) -> int:
    """Publish only a complete fixture set, retaining the first property per model."""
    if max_per_benchmark < 1:
        raise ValueError("max-per-benchmark must be positive")
    corpus = get_benchmarks_root(benchmarks_root, required=True)
    output = check_destination(output_dir, corpus)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".torchonnx-data-") as temp:
        stage = Path(temp) / "generated"
        stage.mkdir(mode=0o700)
        for category in find_benchmarks(str(corpus)):
            for model in get_models_from_benchmarks(category, max_per_benchmark):
                dest = get_model_data_path(model, corpus, data_root=stage)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists(follow_symlinks=False):
                    raise ValueError(f"duplicate fixture output for {model}")
                if not generate_test_data(model, dest.parent) or not dest.is_file():
                    raise ValueError(f"could not generate test data for {model}")
                count += 1
        if not count:
            raise ValueError(f"no models found in {corpus}")
        if output.exists(follow_symlinks=False):
            raise FileExistsError(output)
        stage.rename(output)
    return count


def main() -> None:
    """Generate optional test data and print the corresponding reader setting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-per-benchmark", type=int, default=20)
    args = parser.parse_args()
    try:
        count = build_test_data(args.benchmarks_root, args.output_dir, args.max_per_benchmark)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Generated {count} model fixtures")
    print(
        f"export TORCHONNX_TEST_DATA_ROOT={shlex.quote(str(args.output_dir.expanduser().resolve()))}"
    )


if __name__ == "__main__":
    main()

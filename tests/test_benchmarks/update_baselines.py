#!/usr/bin/env python3
"""Update reviewed conversion baselines from explicit external candidates.

Run pytest with --torchonnx-output DIR and inspect changes using
python update_baselines.py --results-dir DIR --dry-run.
"""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def update_benchmark(
    benchmark_name: str,
    results_dir: Path,
    baselines_dir: Path,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Update baselines for one benchmark.

    :param benchmark_name: Name of benchmark.

    :param results_dir: Root results directory (the selected directory).

    :param baselines_dir: Root baselines directory.

    :param dry_run: If True, only show what would be copied.

    :return: Tuple of (success_count, total_count)
    """
    if not benchmark_name or Path(benchmark_name).name != benchmark_name or benchmark_name == "..":
        raise ValueError("expected a single benchmark name")
    source = results_dir / benchmark_name
    target = baselines_dir / benchmark_name
    if source.is_symlink() or target.is_symlink() or baselines_dir.is_symlink():
        raise ValueError("refusing a linked benchmark directory")
    # A filtered pytest run only produces some pairs. Never replace the whole directory.
    files = sorted(p for p in source.rglob("*") if p.suffix in {".py", ".pth"})
    for path in files:
        relative = path.relative_to(source)
        if (target / relative).resolve() != target.resolve() / relative:
            raise ValueError(f"redirected baseline path: {relative}")
    if not files or any(
        p.is_symlink() or not p.is_file() or not p.with_suffix(suffix).is_file()
        for p in files
        for suffix in (".py", ".pth")
    ):
        raise ValueError(f"expected complete conversion pairs in {source}")
    if dry_run:
        print(f"  [DRY-RUN] Would copy {len(files)} files into {target}")
        return 1, 1
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        for p in files:
            staged = Path(tmp) / p.relative_to(source)
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, staged)
        for p in files:
            relative = p.relative_to(source)
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / relative).replace(target / relative)
    print(f"  [OK] Updated {len(files)} files in {target}")
    return 1, 1


def _parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.

    :return: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Update baselines by copying the selected directory to baselines/",
        epilog="Example: python update_baselines.py --results-dir DIR --benchmark acasxu_2023",
    )
    parser.add_argument(
        "--benchmark",
        help="Update specific benchmark only (e.g., acasxu_2023)",
        default=None,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be copied without making changes",
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.benchmark and (
        Path(args.benchmark).name != args.benchmark or args.benchmark in {".", ".."}
    ):
        parser.error("expected a single benchmark name")
    return args


def _get_benchmarks_to_update(args: argparse.Namespace, results_dir: Path) -> list[str] | None:
    """Determine which benchmarks to update.

    :param args: Parsed arguments.

    :param results_dir: Path to results directory.

    :return: List of benchmark names or None if error
    """
    if args.benchmark:
        benchmark_path = results_dir / args.benchmark
        if not benchmark_path.exists():
            print(f"Error: Benchmark '{args.benchmark}' not found in the selected directory")
            print(f"\nAvailable benchmarks in {results_dir}:")
            for bench in sorted(results_dir.iterdir()):
                if bench.is_dir():
                    print(f"  - {bench.name}")
            return None
        return [args.benchmark]

    benchmarks = [bench.name for bench in sorted(results_dir.iterdir()) if bench.is_dir()]
    return benchmarks or None


def main() -> int:
    """Update baselines from results directory."""
    args = _parse_arguments()

    # Setup paths
    test_dir = Path(__file__).parent
    results_dir = args.results_dir.expanduser().resolve()
    if results_dir.is_relative_to(test_dir.resolve().parents[1]):
        raise ValueError("choose a candidate directory outside the checkout")
    baselines_dir = test_dir / "baselines"

    # Check results directory exists
    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        print("\nUse --torchonnx-output to export fresh candidates.")
        return 1

    # Create baselines directory if missing
    if not args.dry_run:
        baselines_dir.mkdir(exist_ok=True)

    # Find benchmarks to update
    benchmarks_to_update = _get_benchmarks_to_update(args, results_dir)
    if not benchmarks_to_update:
        print("No benchmarks found in the selected directory")
        return 1

    # Update baselines
    print(f"{'[DRY-RUN] ' if args.dry_run else ''}Updating baselines from the selected directory")
    print(f"Benchmarks: {len(benchmarks_to_update)}")
    print("=" * 80)

    total_success = 0
    total_count = 0

    for benchmark_name in benchmarks_to_update:
        print(f"\n{benchmark_name}:")
        success, count = update_benchmark(
            benchmark_name, results_dir, baselines_dir, dry_run=args.dry_run
        )
        total_success += success
        total_count += count

        if count > 0:
            print(f"  {success}/{count} benchmarks copied")

    print("\n" + "=" * 80)
    print(f"{'[DRY-RUN] ' if args.dry_run else ''}Baseline update complete!")
    print(f"Total: {total_success}/{total_count} benchmarks copied")

    if not args.dry_run and total_success > 0:
        print(f"\nBaselines updated in: {baselines_dir}")
        print("Run test_torchonnx_regression.py to verify")

    return 0


if __name__ == "__main__":
    sys.exit(main())

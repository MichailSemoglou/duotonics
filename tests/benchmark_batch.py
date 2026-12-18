"""
Benchmark one fixed duotone batch on the bundled sample image.

Run with:
    python tests/benchmark_batch.py

The report records the interpreter, OpenCV, and NumPy versions so timings
from different environments can be compared honestly. This file is not named
test_*.py, so pytest does not execute the benchmark in the default run.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import duotone_generator as dg

SAMPLE_IMAGE = Path(__file__).resolve().parent / "data" / "sample.png"
DEFAULT_COUNT = 100
DEFAULT_REPEATS = 3


def run_batch(count: int, repeats: int) -> list[float]:
    """Time `repeats` seeded batches in fresh temporary output directories."""
    timings: list[float] = []
    with tempfile.TemporaryDirectory() as workdir:
        for run_index in range(repeats):
            output_dir = Path(workdir) / f"run_{run_index}"
            output_dir.mkdir()
            started = time.perf_counter()
            dg.convert_to_duotone(
                str(SAMPLE_IMAGE),
                output_dir=str(output_dir),
                count=count,
                seed=0,
                space="srgb",
                curve="linear",
            )
            timings.append(time.perf_counter() - started)
    return timings


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark and print its report."""
    parser = argparse.ArgumentParser(
        description="Benchmark one fixed duotone batch on a bundled image."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        help=f"variations per batch (default: {DEFAULT_COUNT}).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"timed batches (default: {DEFAULT_REPEATS}).",
    )
    args = parser.parse_args(argv)
    if args.count < 1 or args.repeats < 1:
        parser.error("--count and --repeats must be positive.")
    if not SAMPLE_IMAGE.is_file():
        parser.error(f"Bundled sample image not found: {SAMPLE_IMAGE}")

    image = cv2.imread(str(SAMPLE_IMAGE))
    timings = run_batch(args.count, args.repeats)
    width, height = image.shape[1], image.shape[0]

    print("Duotonics batch benchmark")
    print(f"image: {SAMPLE_IMAGE.name} ({width}x{height})")
    print(f"variations: {args.count}")
    print(f"repeats: {args.repeats}")
    print(f"python: {platform.python_version()}")
    print(f"opencv: {cv2.__version__}")
    print(f"numpy: {np.__version__}")
    for index, elapsed in enumerate(timings, start=1):
        print(f"run {index}: {elapsed:.3f} s")
    print(f"best: {min(timings):.3f} s")
    print(f"median: {statistics.median(timings):.3f} s")


if __name__ == "__main__":
    main()

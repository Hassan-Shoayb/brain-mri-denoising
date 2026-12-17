"""Revision 2 CPU timing on already decoded arrays. No data access or scoring."""

import hashlib
from statistics import median
from time import perf_counter_ns

import numpy as np

from . import filters
from .filter_config import EXPERIMENT_CONFIG
from .metric_config import load_metric_config
from .pilot import APPROVED


def order(matrix: dict[int, dict[str, str]]) -> tuple[list[str], list[str]]:
    """Return the fixed row-major filtered cells and exactly one PCG64 shuffle."""
    approved = load_metric_config().matrix
    if matrix != approved or any(type(n) is not int for n in matrix):
        raise ValueError("Expected the approved 35-cell matrix")
    original = [
        matrix[n][code]
        for n in (1, 3, 5, 7, 9)
        for code in ("G1", "G2", "M1", "M2", "N1", "N2")
    ]
    shuffled = original.copy()
    np.random.Generator(np.random.PCG64(42)).shuffle(shuffled)
    if len(set(shuffled)) != 30 or sorted(shuffled) != sorted(original):
        raise ValueError("Benchmark order must include every filtered cell once")
    return original, shuffled


def _fingerprint(noisy, output):
    filters._check_volume_result(noisy, output)
    return hashlib.sha256(memoryview(output)).hexdigest()


def benchmark_cell(noisy: np.ndarray, code: str) -> tuple[np.ndarray, dict]:
    """Warm up once, time three complete passes and retain timed pass one.

    The runner supplies the original noisy volume. Validation, configuration
    and fingerprinting stay outside every perf_counter_ns interval.
    """
    if code == "U":
        raise ValueError("Unfiltered controls have no benchmark")
    if (
        hashlib.sha256(EXPERIMENT_CONFIG.read_bytes()).hexdigest()
        != APPROVED["configs/experiment.yaml"]
    ):
        raise ValueError("Filter settings differ from the approved specification")
    filters._check_image(noisy, 3)
    spec = filters._select(code)

    warm = filters._filter_volume(noisy, spec)
    hashes = [_fingerprint(noisy, warm)]
    del warm
    elapsed_ns = []
    for repetition in range(1, 4):
        start = perf_counter_ns()
        output = filters._filter_volume(noisy, spec)
        duration = perf_counter_ns() - start

        if duration <= 0:
            raise RuntimeError(f"Invalid elapsed time for {code} pass {repetition}")
        elapsed_ns.append(duration)
        hashes.append(_fingerprint(noisy, output))
        if hashes[-1] != hashes[0]:
            raise ValueError(
                f"{code} timed pass {repetition} differs from warm-up. "
                f"SHA-256 values {hashes}, elapsed ns {elapsed_ns}"
            )
        if repetition == 1:
            selected = output
        # Release each later pass before the next clock starts.
        del output

    seconds = [ns / 1_000_000_000 for ns in elapsed_ns]
    return selected, {
        "elapsed_ns": elapsed_ns,
        "elapsed_seconds": seconds,
        "median_seconds": median(seconds),
        "output_sha256": hashes,
    }

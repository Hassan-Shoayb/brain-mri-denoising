"""Benchmark regression checks using synthetic arrays and simulated clock ticks."""

import hashlib

import numpy as np
import pytest

from mri_denoising import benchmark, filters
from mri_denoising.metric_config import load_metric_config

METHODS = ("G1", "G2", "M1", "M2", "N1", "N2")


@pytest.fixture
def noisy():
    # Unequal axial planes, a non-contiguous view and intensities above 255.
    volume = np.arange(3 * 13 * 17, dtype=np.float64).reshape(3, 13, 17)[:, :, ::-1]
    volume.setflags(write=False)
    return volume


def test_fresh_single_shuffle():
    matrix = load_metric_config().matrix
    original = [f"n{n:02d}-{code}" for n in (1, 3, 5, 7, 9) for code in METHODS]
    # Fixed independently with NumPy 2.4.6, PCG64(42), one list shuffle.
    shuffled = """
        n09-N2 n05-N1 n03-G2 n09-G2 n09-G1 n07-N1 n01-N2 n07-M2 n09-M1 n03-N1
        n07-G2 n07-M1 n03-M2 n03-G1 n07-G1 n01-M2 n01-G1 n05-M2 n05-N2 n07-N2
        n05-G1 n03-N2 n05-M1 n09-N1 n01-M1 n01-N1 n09-M2 n01-G2 n05-G2 n03-M1
    """.split()
    assert benchmark.order(matrix) == (original, shuffled)
    assert benchmark.order(matrix) == (original, shuffled)


def test_shuffle_rejects_missing_and_duplicate_cells():
    matrix = load_metric_config().matrix
    del matrix[3]["M1"]
    with pytest.raises(ValueError, match="35-cell"):
        benchmark.order(matrix)
    matrix[3]["M1"] = "n03-M2"
    with pytest.raises(ValueError, match="35-cell"):
        benchmark.order(matrix)


@pytest.mark.parametrize("code", ("U", *METHODS))
def test_resolved_volume_matches_original_apis(code, noisy, monkeypatch):
    before = noisy.copy()
    expected = np.stack([filters.filter_slice(plane, code) for plane in noisy])
    ordinary = filters.filter_volume(noisy, code)
    prepared = filters._filter_volume(noisy, filters._select(code))
    for output in (ordinary, prepared):
        np.testing.assert_array_equal(output, expected, strict=True)
        assert not np.shares_memory(noisy, output)

    if code != "U":
        ticks = iter([0, 12, 20, 24, 30, 38])
        monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))
        selected, record = benchmark.benchmark_cell(noisy, code)
        np.testing.assert_array_equal(selected, expected, strict=True)
        assert (
            record["output_sha256"]
            == [hashlib.sha256(expected.tobytes()).hexdigest()] * 4
        )
    np.testing.assert_array_equal(noisy, before, strict=True)


def test_timer_boundaries_and_first_timed_output(noisy, monkeypatch):
    events = []
    passes = []
    ticks = iter([0, 9, 20, 22, 30, 34])
    operation = filters._filter_volume

    def tick():
        events.append("clock")
        return next(ticks)

    def observe(function, name):
        def wrapped(*args):
            events.append(name)
            return function(*args)

        return wrapped

    def checked_pass(volume, spec):
        assert volume is noisy
        events.append("volume")
        passes.append(operation(volume, spec))
        return passes[-1]

    monkeypatch.setattr(benchmark, "perf_counter_ns", tick)
    monkeypatch.setattr(filters, "_filter_volume", checked_pass)
    for name in ("_check_image", "load_filters", "_check_volume_result"):
        monkeypatch.setattr(filters, name, observe(getattr(filters, name), name))
    monkeypatch.setattr(
        benchmark, "_fingerprint", observe(benchmark._fingerprint, "hash")
    )

    output, record = benchmark.benchmark_cell(noisy, "G2")
    assert (
        events
        == ["_check_image", "load_filters", "volume", "hash", "_check_volume_result"]
        + ["clock", "volume", "clock", "hash", "_check_volume_result"] * 3
    )
    assert output is passes[1]  # Timed pass one, deliberately the slowest.
    assert record["elapsed_ns"] == [9, 2, 4]
    assert record["elapsed_seconds"] == [9e-9, 2e-9, 4e-9]
    assert record["median_seconds"] == 4e-9


def test_single_ulp_change_rejected(noisy, monkeypatch):
    ticks = iter(range(6))
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))
    passes = [noisy.copy() for _ in range(4)]
    passes[-1][0, 2, 3] = np.nextafter(passes[-1][0, 2, 3], np.inf)
    monkeypatch.setattr(filters, "_filter_volume", lambda *args: passes.pop(0))
    with pytest.raises(ValueError, match="timed pass 3 differs"):
        benchmark.benchmark_cell(noisy, "M1")


def test_invalid_duration_rejected(noisy, monkeypatch):
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: 0)
    with pytest.raises(RuntimeError, match="Invalid elapsed time"):
        benchmark.benchmark_cell(noisy, "M1")


def test_rejection_before_warmup(noisy, tmp_path, monkeypatch):
    monkeypatch.setattr(filters, "_filter_volume", lambda *args: pytest.fail("warm-up"))
    with pytest.raises(ValueError, match="control"):
        benchmark.benchmark_cell(noisy, "U")
    with pytest.raises(ValueError, match="identifier"):
        benchmark.benchmark_cell(noisy, "N3")
    with pytest.raises(TypeError, match="float64"):
        benchmark.benchmark_cell(noisy.astype(np.float32), "M2")
    changed = tmp_path / "experiment.yaml"
    changed.write_text(benchmark.EXPERIMENT_CONFIG.read_text() + "\n")
    monkeypatch.setattr(benchmark, "EXPERIMENT_CONFIG", changed)
    with pytest.raises(ValueError, match="settings differ"):
        benchmark.benchmark_cell(noisy, "N1")

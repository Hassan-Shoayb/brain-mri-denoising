"""Synthetic records only. No data access, filtering or timing."""

import csv
from dataclasses import replace
from math import inf, nan

import numpy as np
import pytest

from mri_denoising.full_tables import _csv, summarise
from mri_denoising.metrics import Evaluation


@pytest.fixture(scope="module")
def measurements():
    # Include some empty tissue slices, shared contacts and a non-interface voxel.
    reference = np.arange(181 * 11 * 13, dtype=np.float64).reshape(181, 11, 13)
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[1:, 5, 5:9] = (3, 2, 3, 3)
    return Evaluation(reference, labels).measure(reference + 1 / 3)


@pytest.fixture
def design(measurements):
    results = {}
    timings = {}
    position = 30
    for noise in (1, 3, 5, 7, 9):
        for code in ("U", "G1", "G2", "M1", "M2", "N1", "N2"):
            key = f"n{noise:02d}-{code}"
            results[key] = measurements
            if code == "U":
                timings[key] = None
                continue
            timings[key] = {
                "position": position,
                "elapsed_ns": [3_123_456_789, 1_000_000_000, 2_000_000_000],
                "elapsed_seconds": [3.123456789, 1.0, 2.0],
                "median_seconds": 2.0,
                "output_sha256": ["a" * 64] * 4,
            }
            position -= 1
    return results, timings


def _load(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as data:
        return list(csv.DictReader(data))


def test_full_tables_round_trip_all_cells_and_pairs(tmp_path, design):
    results, timings = design
    out = summarise(tmp_path, results, timings)
    assert out["totals"] == {
        "volume_records": 35,
        "slice_records": 6335,
        "control_comparisons": 30,
        "strength_comparisons": 15,
        "warmups": 30,
        "timed_repetitions": 90,
        "filtered_passes": 120,
    }
    rows = _load(tmp_path, "volumes.csv")
    assert [r["evaluation_id"] for r in rows] == list(results)
    assert rows[0]["median_seconds"] == "NA"
    assert rows[1]["median_seconds"] == "2.0"
    slices = _load(tmp_path, "slices.csv")
    assert [(r["evaluation_id"], int(r["index"])) for r in slices] == [
        (key, i) for key in results for i in range(181)
    ]
    assert slices[0]["primary_psnr"] == "NA"
    assert slices[0]["secondary_psnr"] != "NA"
    assert slices[1]["pairs"] == "2"
    assert slices[1]["boundary_voxels"] == "3"
    sample = results["n01-U"].slices[1]
    assert (
        float(slices[1]["primary_squared_error_sum"])
        == sample.primary.squared_error_sum
    )
    assert float(slices[1]["signed_contrast_bias"]) == sample.signed_contrast_bias
    times = _load(tmp_path, "timings.csv")
    assert [int(t["position"]) for t in times] == list(range(1, 31))
    assert times[0]["evaluation_id"] == "n09-N2"
    assert times[0]["repeat_1_ns"] == "3123456789"
    assert times[0]["repeat_1_s"] == "3.123456789"
    assert times[0]["median_seconds"] == "2.0"
    for table, count in [("controls", 30), ("strengths", 15)]:
        pairs = _load(tmp_path, f"{table}.csv")
        assert len(pairs) == count
        assert all(len(p["changes"]) == 7 for p in out[table])
        assert [(r["evaluated"], r["baseline"]) for r in pairs] == [
            (p["evaluated"], p["baseline"]) for p in out[table]
        ]
    scores = _load(tmp_path, "discordance.csv")
    assert len(scores) == 4
    assert all(r["denominator"] == "0" and r["percentage"] == "NA" for r in scores)
    markdown = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert "3.123456789" in markdown and "n03-G2 − n03-G1" in markdown
    assert all(key in markdown for key in results)


def test_descriptive_ids_ties_missing_and_denominator(tmp_path, design):
    results, timings = design
    # Alter only the pooled scores to exercise descriptive reporting in isolation.
    for code, psnr, error in [
        ("U", 10.0, 2.0),
        ("G1", 12.0, 3.0),
        ("G2", inf, 1.0),
        ("M1", 11.0, 2.0 + 1e-13),
        ("M2", 11.0, None),
        ("N1", None, 1.0),
        ("N2", 8.0, 1.0),
    ]:
        key = f"n01-{code}"
        v = results[key].volume
        pooled = replace(
            v, primary=replace(v.primary, psnr=psnr), boundary_contrast_error=error
        )
        results[key] = replace(results[key], volume=pooled)

    out = summarise(tmp_path, results, timings)
    scores = out["discordance"]
    d = scores["primary_psnr"]
    assert d["total_filtered"] == 30
    assert (d["quality_improvements"], d["quality_ties"], d["quality_declines"]) == (
        4,
        24,
        1,
    )
    assert d["quality_missing"] == 1
    assert d["missing_comparisons"] == 2
    assert d["missing_reasons"] == {
        "n01-N1": ["n01-N1 has undefined primary_psnr"],
        "n01-M2": ["n01-M2 has undefined boundary_contrast_error"],
    }
    assert d["eligible_ids"] == ["n01-G1", "n01-G2", "n01-M1"]
    assert d["discordant_ids"] == ["n01-G1"]
    assert d["boundary_improvement_ids"] == ["n01-G2"]
    assert d["boundary_tie_ids"] == ["n01-M1"]
    assert (
        d["boundary_deteriorations"]
        == d["boundary_ties"]
        == d["boundary_improvements"]
        == 1
    )
    assert (d["numerator"], d["denominator"], d["proportion"]) == (1, 3, 1 / 3)
    assert d["percentage"] == pytest.approx(100 / 3)
    for key in ["primary_ssim", "secondary_ssim", "secondary_psnr"]:
        assert scores[key]["denominator"] == 0
        assert scores[key]["proportion"] is scores[key]["percentage"] is None
    assert _load(tmp_path, "controls.csv")[1]["primary_psnr_delta"] == "+inf"
    assert _load(tmp_path, "controls.csv")[4]["primary_psnr_direction"] == "NA"


def test_csv_special_values_and_write_protection(tmp_path):
    path = tmp_path / "synthetic.csv"
    _csv(path, [{"a": inf, "b": -inf, "c": None}])
    assert _load(tmp_path, "synthetic.csv") == [{"a": "+inf", "b": "-inf", "c": "NA"}]
    with pytest.raises(FileExistsError):
        _csv(path, [{"a": "replacement"}])
    with pytest.raises(ValueError, match="NaN"):
        _csv(tmp_path / "invalid.csv", [{"a": nan}])


def test_reject_missing_cells_and_repeated_slices_before_writing(tmp_path, design):
    results, timings = design
    original = results.pop("n09-N2")
    with pytest.raises(ValueError, match="experimental cells"):
        summarise(tmp_path, results, timings)
    results["n09-N2"] = replace(
        original, slices=original.slices[:-1] + original.slices[:1]
    )
    with pytest.raises(ValueError, match="slices"):
        summarise(tmp_path, results, timings)
    results["n09-N2"] = replace(original, data_range=99.0)
    with pytest.raises(ValueError, match="reference range"):
        summarise(tmp_path, results, timings)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("elapsed_ns", [1, 2]),
        ("elapsed_seconds", [3.0, 1.0, 2.0]),
        ("median_seconds", 1.0),
        ("output_sha256", ["a" * 64] * 3 + ["b" * 64]),
        ("position", 1),
    ],
)
def test_reject_inconsistent_timings(tmp_path, design, field, invalid):
    results, timings = design
    timings["n01-G1"][field] = invalid
    with pytest.raises(ValueError, match="benchmark"):
        summarise(tmp_path, results, timings)
    assert not list(tmp_path.iterdir())


def test_controls_never_assigned_times(tmp_path, design):
    results, timings = design
    timings["n01-U"] = timings["n01-G1"]
    with pytest.raises(ValueError, match="Control"):
        summarise(tmp_path, results, timings)

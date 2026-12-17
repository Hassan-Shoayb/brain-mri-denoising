"""Protocol revision 2 comparisons, verified with synthetic measurement records."""

from dataclasses import replace
from itertools import product
from math import inf, nan, nextafter

import pytest

from mri_denoising.comparisons import (
    Change,
    Discordance,
    Record,
    compare_controls,
    compare_strengths,
    compare_values,
    discordance,
)

METHODS = ("U", "G1", "G2", "M1", "M2", "N1", "N2")
SCORES = tuple(product(("primary", "secondary"), ("psnr", "ssim")))


def cell(noise, method, **measurements):
    return Record(f"n{noise:02d}-{method}", noise, method, **measurements)


@pytest.mark.parametrize(
    ("a", "b", "tie"),
    [
        (1e-12, 0.0, True),
        (nextafter(1e-12, inf), 0.0, False),
        (1e6 + 5e-7, 1e6, True),
        (1e6 + 2e-6, 1e6, False),
        (-1e6, -1e6 - 5e-7, True),
        # An additive combination of the two tolerances would wrongly tie here.
        (1.0 + 1.5e-12, 1.0, False),
    ],
)
def test_i_symmetric_tie_preserves_unrounded_effect(a, b, tie):
    assert compare_values(a, b) == Change(a - b, "tie" if tie else "increase")
    assert compare_values(b, a) == Change(b - a, "tie" if tie else "decrease")


def test_i_infinite_psnr_and_missing_are_distinct():
    assert compare_values(inf, inf, psnr=True) == Change(None, "tie")
    assert compare_values(inf, 15, psnr=True) == Change(inf, "increase")
    assert compare_values(15, inf, psnr=True) == Change(-inf, "decrease")
    for a, b in [(None, None), (None, 15), (15, None), (inf, None), (None, inf)]:
        assert compare_values(a, b, psnr=True) == Change(None, None)


@pytest.mark.parametrize("value", [nan, -inf, inf, True, "NA", 2j])
def test_reject_invalid_measurements_even_if_other_value_is_missing(value):
    with pytest.raises(ValueError):
        compare_values(None, value)
    with pytest.raises(ValueError):
        cell(1, "U", primary_ssim=value)
    if value != inf:
        with pytest.raises(ValueError):
            cell(1, "U", primary_psnr=value)


def test_overflow_and_invalid_absolute_errors_require_investigation():
    with pytest.raises(ValueError, match="overflow"):
        compare_values(1e308, -1e308)
    for name in ("boundary_mae", "non_interface_mae", "boundary_contrast_error"):
        with pytest.raises(ValueError, match="negative"):
            cell(1, "U", **{name: -1.0})


@pytest.mark.parametrize(("region", "score"), SCORES)
def test_j_discordance_is_separate_for_each_score_and_region(region, score):
    key = f"{region}_{score}"
    # Other columns stay tied, so accidentally pooling columns changes the result.
    base = {f"{r}_{s}": 0.4 for r, s in SCORES}
    records = [cell(n, "U", **base, boundary_contrast_error=2) for n in (1, 3)]
    errors = (3, 4, 2 + 1e-13, 1, 0, 0.5)
    for method, error in zip(METHODS[1:], errors, strict=True):
        records.append(
            cell(1, method, **(base | {key: 0.5}), boundary_contrast_error=error)
        )

    # Quality tie, decline, missing quality, and gain with missing error.
    for method, quality, error in (
        ("G1", 0.4 + 1e-13, 3),
        ("G2", 0.3, 3),
        ("M1", None, 3),
        ("M2", 0.5, None),
    ):
        records.append(
            cell(3, method, **(base | {key: quality}), boundary_contrast_error=error)
        )

    pairs = compare_controls(reversed(records))
    assert len(pairs) == 10
    assert [p.trade_off(region, score) for p in pairs] == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        None,
        None,
    ]
    assert pairs[2].changes["boundary_contrast_error"].direction == "tie"
    assert pairs[6].changes[key].direction == "tie"
    assert pairs[6].changes[key].delta > 0
    assert discordance(pairs, region, score) == Discordance(2, 6, 1 / 3)
    for r, s in SCORES:
        if (r, s) != (region, score):
            assert discordance(pairs, r, s) == Discordance(0, 0, None)


def test_every_direction_combination_is_preserved():
    directions = {0: "decrease", 0.5: "tie", 1: "increase", None: None}
    control = cell(1, "U", primary_ssim=0.5, boundary_contrast_error=0.5)
    for quality, error in product(directions, repeat=2):
        evaluated = cell(1, "G1", primary_ssim=quality, boundary_contrast_error=error)
        (pair,) = compare_controls([control, evaluated])
        assert pair.changes["primary_ssim"].direction == directions[quality]
        assert pair.changes["boundary_contrast_error"].direction == directions[error]
        expected = None if None in (quality, error) else quality == error == 1
        assert pair.trade_off("primary", "ssim") is expected


def test_complete_design_matches_controls_and_rq3_within_noise():
    records = [
        cell(
            n,
            method,
            primary_psnr=n + i,
            boundary_mae=n,
            non_interface_mae=20 - n - i,
            boundary_contrast_error=n + 2 * i,
            signed_contrast_bias=-i,
        )
        for n in (1, 3, 5, 7, 9)
        for i, method in enumerate(METHODS)
    ]
    assert len({r.evaluation_id for r in records}) == 35
    controls = compare_controls(reversed(records))
    assert len(controls) == 30
    assert controls == compare_controls(records)
    for pair in controls:
        i = METHODS.index(pair.evaluated.method)
        assert pair.baseline.method == "U"
        assert pair.baseline.noise_percent == pair.evaluated.noise_percent
        assert pair.changes["primary_psnr"] == Change(i, "increase")
        assert pair.changes["boundary_mae"] == Change(0, "tie")
        assert pair.changes["non_interface_mae"] == Change(-i, "decrease")
        assert pair.evaluated.signed_contrast_bias == -i

    strengths = compare_strengths(reversed(records))
    assert len(strengths) == 15
    assert [(p.evaluated.method, p.baseline.method) for p in strengths] == [
        ("G2", "G1"),
        ("M2", "M1"),
        ("N2", "N1"),
    ] * 5
    for pair in strengths:
        assert pair.baseline.noise_percent == pair.evaluated.noise_percent
        assert pair.changes["non_interface_mae"] == Change(-1, "decrease")
        assert pair.changes["boundary_contrast_error"] == Change(2, "increase")
    with pytest.raises(ValueError, match="same-noise control"):
        discordance(strengths, "primary", "psnr")


def test_infinite_psnr_in_records_and_discordance():
    records = [
        cell(1, "U", primary_psnr=inf, boundary_contrast_error=0),
        cell(1, "M1", primary_psnr=inf, boundary_contrast_error=5),
        cell(1, "M2", primary_psnr=1, boundary_contrast_error=5),
        cell(3, "U", primary_psnr=1, boundary_contrast_error=0),
        cell(3, "M1", primary_psnr=inf, boundary_contrast_error=5),
    ]
    pairs = compare_controls(records)
    assert [p.changes["primary_psnr"] for p in pairs] == [
        Change(None, "tie"),
        Change(-inf, "decrease"),
        Change(inf, "increase"),
    ]
    assert discordance(pairs, "primary", "psnr") == Discordance(1, 1, 1.0)


@pytest.mark.parametrize(
    "record",
    [
        Record("n01-M1", 3, "M1"),
        Record("n01-G1", 1, "M1"),
        Record("n01-U", True, "U"),
        Record("n01-U", 1.0, "U"),
        cell(1, "G3"),
        cell(0, "U"),
        cell(2, "U"),
    ],
)
def test_invalid_matrix_membership(record):
    with pytest.raises(ValueError, match="matrix"):
        compare_controls([record])


def test_missing_or_ambiguous_baselines_and_duplicate_cells():
    u, g = cell(1, "U"), cell(1, "G1")
    with pytest.raises(ValueError, match="Missing"):
        compare_controls([g])
    with pytest.raises(ValueError, match="Missing"):
        compare_controls([g, cell(3, "U")])
    with pytest.raises(ValueError, match="both"):
        compare_strengths([g, cell(3, "G2")])
    for records in ([g, u, g], [g, u, replace(u, primary_psnr=3)]):
        with pytest.raises(ValueError, match="Duplicate"):
            compare_controls(records)


def test_discordance_rejects_duplicate_cells_and_conflicting_control_records():
    u = cell(1, "U", primary_psnr=1)
    (first,) = compare_controls([u, cell(1, "G1")])
    (second,) = compare_controls([replace(u, primary_psnr=2), cell(1, "G2")])
    with pytest.raises(ValueError, match="Duplicate"):
        discordance([first, first], "primary", "psnr")
    with pytest.raises(ValueError, match="Ambiguous"):
        discordance([first, second], "primary", "psnr")
    with pytest.raises(ValueError, match="same-noise"):
        discordance([replace(first, baseline=cell(3, "U"))], "primary", "psnr")


@pytest.mark.parametrize(("region", "score"), [("other", "psnr"), ("primary", "mae")])
def test_invalid_score_or_region_is_rejected_even_with_no_records(region, score):
    with pytest.raises(ValueError):
        discordance([], region, score)


def test_inconsistent_directions_cannot_change_the_proportion():
    u = cell(1, "U", primary_psnr=10, boundary_contrast_error=0)
    g = cell(1, "G1", primary_psnr=11, boundary_contrast_error=2)
    (pair,) = compare_controls([u, g])
    changed = replace(pair, evaluated=replace(g, primary_psnr=9))
    with pytest.raises(ValueError, match="Inconsistent"):
        discordance([changed], "primary", "psnr")
    with pytest.raises(ValueError, match="matrix"):
        discordance(
            [replace(pair, evaluated=replace(g, method="G2"))], "primary", "psnr"
        )


def test_reference_range_cannot_change_across_cells_or_noise_rows():
    u = cell(1, "U", data_range=200)
    g = cell(1, "G1", data_range=200)
    with pytest.raises(ValueError, match="reference range"):
        compare_controls([u, replace(g, data_range=201)])
    second_row = [cell(3, method, data_range=201) for method in ("U", "G1")]
    with pytest.raises(ValueError, match="reference range"):
        compare_controls([u, g, *second_row])
    mixed = compare_controls([u, g]) + compare_controls(second_row)
    with pytest.raises(ValueError, match="reference range"):
        discordance(mixed, "primary", "ssim")
    with pytest.raises(ValueError, match="reference range"):
        cell(1, "U", data_range=0)

"""Hand-set records only, with an independent check against Milestone 6 logic."""

import json
import math
from copy import deepcopy

import pytest

from mri_denoising.analysis_stats import METRICS, SCORES, analyse, verify_stored
from mri_denoising.comparisons import Record, compare_controls, compare_strengths
from mri_denoising.full_tables import _breakdown, _comparison
from mri_denoising.metrics import results_json


@pytest.fixture
def cells():
    return [
        dict(
            evaluation_id=f"n{n:02d}-{code}",
            noise=n,
            code=code,
            primary_psnr=10 * n + i,
            secondary_psnr=10 * n - i,
            primary_ssim=(10 * n + i) / 100,
            secondary_ssim=n / 10,
            boundary_mae=n + i,
            non_interface_mae=10 * n - i,
            boundary_contrast_error=n + i,
            signed_contrast_bias=-i / 2,
            median_seconds=None if code == "U" else i / 10,
        )
        for n in (1, 3, 5, 7, 9)
        for i, code in enumerate(("U", "G1", "G2", "M1", "M2", "N1", "N2"))
    ]


def test_complete_pairing_reproducible_and_immutable(cells):
    before = deepcopy(cells)
    tables = analyse(cells)
    assert tables == analyse(cells[::-1])
    assert cells == before
    assert len(tables["controls"]) == 30
    assert len(tables["strengths"]) == 15
    for i, row in enumerate(tables["controls"]):
        assert row["baseline"] == row["evaluated"][:4] + "U"
        assert row["primary_psnr_delta"] == i % 6 + 1
        assert row["signed_contrast_bias_delta"] == -(i % 6 + 1) / 2
        assert "trade_off" not in row
    for row in tables["strengths"]:
        assert row["evaluated"].endswith("2")
        assert row["baseline"] == row["evaluated"][:-1] + "1"
        assert row["secondary_psnr_delta"] == -1
        assert row["non_interface_mae_delta"] == -1
        assert row["boundary_contrast_error_delta"] == 1
        assert row["signed_contrast_bias_delta"] == -0.5
        assert row["trade_off"] is True
    assert tables["strengths"][0]["boundary_mae_percent"] == 50
    assert tables["strengths"][0]["non_interface_mae_percent"] == -100 / 9


def test_rankings_include_controls_and_keep_bias_separate(cells):
    cells[1]["primary_psnr"] = 16 + 1e-11  # Numerically tied with N2.
    tables = analyse(cells)
    assert len(tables["rankings"]) == 40
    for rank in tables["rankings"]:
        metric = rank["metric"]
        assert metric != "signed_contrast_bias"
        group = [
            c for c in cells if c["noise"] == rank["noise"] and c[metric] is not None
        ]
        ordered = sorted(group, key=lambda c: c[metric], reverse=metric in SCORES)
        for side, extreme in (("best", ordered[0]), ("worst", ordered[-1])):
            assert rank[f"{side}_value"] == extreme[metric]
            assert extreme["evaluation_id"] in rank[f"{side}_ids"]
    assert tables["rankings"][0]["best_ids"] == ["n01-G1", "n01-N2"]
    assert tables["bias"][0] == dict(
        noise=1,
        minimum_ids=["n01-N2"],
        minimum_value=-3,
        maximum_ids=["n01-U"],
        maximum_value=0,
    )


def test_all_directions_denominators_and_zero_baselines(cells):
    for c in cells:
        c.update(primary_psnr=0.0, boundary_mae=0.0, boundary_contrast_error=2.0)
    for c, score, error in zip(
        cells[1:7], (1, 1, 1, 1, -1, None), (3, 1, 2 + 1e-13, None, 1, 1), strict=True
    ):
        c.update(primary_psnr=score, boundary_contrast_error=error)
    tables = analyse(cells)
    gains, _, _, ties = tables["discordance"]
    assert gains["quality_improvements"] == 4
    assert gains["missing_ids"] == ["n01-M2", "n01-N2"]
    assert gains["eligible_ids"] == ["n01-G1", "n01-G2", "n01-M1"]
    assert gains["discordant_ids"] == ["n01-G1"]
    assert gains["boundary_tie_ids"] == ["n01-M1"]
    assert gains["proportion"] == 1 / 3
    assert ties["denominator"] == 0 and ties["proportion"] is None
    assert tables["controls"][0]["boundary_mae_percent"] is None
    assert tables["controls"][2]["boundary_contrast_error_delta"] > 0
    assert tables["strengths"][0]["trade_off"] is False
    assert tables["strengths"][1]["trade_off"] is None
    for score in SCORES:
        rows = [q for q in tables["quadrants"] if q["score"] == score]
        assert len(rows) == 16
        assert all(len(q["ids"]) == q["count"] for q in rows)
        assert sorted(i for q in rows for i in q["ids"]) == sorted(
            c["evaluation_id"] for c in cells if c["code"] != "U"
        )


def test_independent_reconciliation_with_revision_two(cells):
    cells[0]["primary_psnr"] = cells[1]["primary_psnr"] = math.inf
    cells[4]["secondary_psnr"] = math.inf
    cells[5]["boundary_contrast_error"] = None
    records = [
        Record(c["evaluation_id"], c["noise"], c["code"], **{k: c[k] for k in METRICS})
        for c in cells
    ]
    controls = compare_controls(records)
    historical = json.loads(
        results_json(
            {
                "controls": list(map(_comparison, controls)),
                "strengths": list(map(_comparison, compare_strengths(records))),
            }
        )
    )
    discordance = json.loads(
        results_json({k: _breakdown(controls, *k.split("_")) for k in SCORES})
    )
    tables = analyse(cells)
    verify_stored(tables, historical, discordance)
    first = tables["controls"][0]
    assert (
        first["primary_psnr_delta"] is None and first["primary_psnr_direction"] == "tie"
    )
    assert tables["controls"][1]["primary_psnr_delta"] == -math.inf
    assert tables["controls"][3]["secondary_psnr_delta"] == math.inf
    for field in ("eligible_ids", "numerator", "proportion", "discordant_ids"):
        altered = deepcopy(discordance)
        altered["primary_ssim"][field] = None
        with pytest.raises(ValueError, match="discordance"):
            verify_stored(tables, historical, altered)
    historical["strengths"][-1]["changes"]["primary_psnr"]["delta"] = 1.0000000000000002
    with pytest.raises(ValueError, match="strengths"):
        verify_stored(tables, historical, discordance)


def test_reject_invalid_matrix_or_measurements(cells):
    for bad in (cells[1:], cells + [cells[1]], [*cells[:-1], cells[1]]):
        with pytest.raises(ValueError):
            analyse(bad)
    for key, value in (
        ("noise", 3),
        ("code", "N2"),
        ("evaluation_id", "n01-G1"),
        ("boundary_mae", -1),
        ("secondary_ssim", math.nan),
        ("signed_contrast_bias", math.inf),
        ("median_seconds", 0),
    ):
        changed = cells[0] | {key: value}
        with pytest.raises(ValueError):
            analyse([changed, *cells[1:]])

"""Hand-derived numerical cases A–G. No acquisition or filtering is involved."""

import json
from math import inf, log10

import numpy as np
import pytest

from mri_denoising.comparisons import Change, compare_controls
from mri_denoising.metrics import Evaluation, results_json


def _ramp():
    reference = np.arange(225, dtype=np.float64).reshape(1, 15, 15)
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[0, 7, 6:9] = [3, 2, 3]
    labels[0, 9, 9] = 2
    return reference, labels


def test_a_identity():
    reference, labels = _ramp()
    result = Evaluation(reference, labels).measure(reference)
    assert result.data_range == 224
    for s in (*result.slices, result.volume):
        assert (s.boundary_voxels, s.non_interface_voxels, s.pairs) == (3, 1, 2)
        for q in (s.primary, s.secondary):
            assert q.mse == q.squared_error_sum == 0
            assert q.psnr == inf
            assert q.ssim == pytest.approx(1, abs=1e-12)
        assert s.boundary_mae == s.non_interface_mae == 0
        assert s.boundary_contrast_error == s.signed_contrast_bias == 0


@pytest.mark.parametrize("k", [25, -17])
def test_b_constant_offset_even_outside_reference_range(k):
    reference, labels = _ramp()
    s = Evaluation(reference, labels).measure(reference + k).volume
    for q in (s.primary, s.secondary):
        assert q.mse == k**2
        assert q.psnr == pytest.approx(20 * log10(224 / abs(k)), abs=1e-12)
    assert s.boundary_mae == s.non_interface_mae == abs(k)
    assert s.boundary_contrast_error == s.signed_contrast_bias == 0


def test_c_supervisor_example_from_intensities_to_paired_changes():
    reference = np.full((1, 15, 15), 500.0)
    labels = np.zeros(reference.shape, dtype=np.uint8)
    control, evaluated = reference.copy(), reference.copy()
    tissue = np.s_[0, 7, 6:9]
    labels[tissue] = [3, 2, 3]
    reference[tissue] = [700, 500, 700]
    control[tissue] = [750, 550, 750]
    evaluated[tissue] = [660, 500, 740]
    context = Evaluation(reference, labels)
    u, d = context.measure(control), context.measure(evaluated)
    assert u.data_range == d.data_range == 200
    for s in (u.volume, d.volume):
        assert s.primary.voxels == s.boundary_voxels == 3
        assert s.non_interface_voxels == 0 and s.non_interface_mae is None
        assert s.pairs == 2 and s.signed_contrast_bias == 0
        assert s.contrast_signed_sum == 0
    assert u.volume.primary.mse == 2500
    assert d.volume.primary.mse == 3200 / 3
    assert u.volume.primary.psnr == pytest.approx(12.041199826559248, abs=1e-12)
    assert d.volume.primary.psnr == pytest.approx(15.740312677277188, abs=1e-12)
    assert u.volume.boundary_mae == 50
    assert d.volume.boundary_mae == 80 / 3
    assert u.volume.boundary_contrast_error == 0
    assert d.volume.contrast_absolute_sum == 80
    assert d.volume.boundary_contrast_error == 40
    # The identifiers only exercise the matrix lookup. Both inputs are hand-set.
    (pair,) = compare_controls([u.to_record("n05-U"), d.to_record("n05-G1")])
    assert pair.evaluated.data_range == pair.baseline.data_range == 200
    change = pair.changes["primary_psnr"]
    assert change.direction == "increase"
    assert change.delta == pytest.approx(3.6991128507179405, abs=1e-12)
    assert pair.changes["boundary_contrast_error"] == Change(40, "increase")
    assert pair.changes["boundary_mae"].direction == "decrease"
    assert pair.changes["non_interface_mae"] == Change(None, None)
    assert pair.trade_off("primary", "psnr") is True


@pytest.mark.parametrize(
    "original,changed,expected",
    [
        ((500, 700), (500, 640), -60),  # D. Positive contrast reduced by 60.
        ((500, 700), (700, 500), -400),  # E. +200 becomes -200.
        ((700, 500), (700, 550), 50),  # -200 becomes -150.
    ],
)
def test_d_e_signed_pair_contrast(original, changed, expected):
    reference = np.array([[original]], dtype=np.float64)
    evaluated = np.array([[changed]], dtype=np.float64)
    labels = np.array([[[2, 3]]])
    s = Evaluation(reference, labels).measure(evaluated).volume
    assert s.pairs == 1
    assert s.boundary_contrast_error == abs(expected)
    assert s.signed_contrast_bias == expected


def test_f_pool_squared_errors_before_division_and_logarithm():
    reference = np.zeros((2, 11, 11))
    reference[1, 0, 0] = 10  # Outside tissue. Slice 0 alone has range 0.
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[0, 5, 5] = 2
    labels[1, 5, 4:7] = 2
    evaluated = reference.copy()
    evaluated[0, 5, 5] = 1
    evaluated[1, 5, 4:7] = 3
    result = Evaluation(reference, labels).measure(evaluated)
    a, b = (s.primary for s in result.slices)
    q = result.volume.primary
    assert result.data_range == 10
    assert (a.voxels, b.voxels, q.voxels) == (1, 3, 4)
    assert (a.squared_error_sum, b.squared_error_sum, q.squared_error_sum) == (
        1,
        27,
        28,
    )
    assert (a.mse, b.mse, q.mse) == (1, 9, 7)
    assert a.psnr == 20
    assert b.psnr == pytest.approx(10.457574905606752, abs=1e-12)
    assert q.psnr == pytest.approx(11.54901959985743, abs=1e-12)
    assert q.mse != (a.mse + b.mse) / 2
    assert q.psnr != pytest.approx((a.psnr + b.psnr) / 2)
    assert result.volume.non_interface_absolute_sum == 10
    assert result.volume.non_interface_mae == 10 / 4
    assert result.volume.secondary.mse == 28 / 242
    assert result.to_record("n01-M1").primary_psnr == q.psnr


def test_g_all_regions_empty_except_whole_volume():
    reference, labels = _ramp()
    labels.fill(0)
    result = Evaluation(reference, labels).measure(reference + 2)
    for s in (*result.slices, result.volume):
        assert s.primary.voxels == s.primary.centres == 0
        assert s.primary.mse is s.primary.psnr is s.primary.ssim is None
        assert s.pairs == s.boundary_voxels == s.non_interface_voxels == 0
        assert s.boundary_mae is s.non_interface_mae is None
        assert s.boundary_contrast_error is s.signed_contrast_bias is None
        assert s.contrast_absolute_sum == s.contrast_signed_sum == 0
        assert s.secondary.voxels == 225 and s.secondary.mse == 4
        assert s.secondary.centres == 25 and s.secondary.ssim is not None


def test_g_mixed_empty_slices_and_shared_endpoints():
    reference = np.zeros((3, 13, 13))
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[0, 6, 6:8] = [2, 3]
    labels[1, 6, 6] = 2
    labels[1, [5, 6, 6, 7], [6, 5, 7, 6]] = 3
    labels[2, 6, 6] = 2
    reference[labels == 3] = 10
    evaluated = reference.copy()
    evaluated[0, 6, 7] += 2
    evaluated[1, 6, 6] += 4  # One GM voxel shared by four contacts.
    evaluated[2, 6, 6] -= 9
    result = Evaluation(reference, labels).measure(evaluated)
    assert [s.index for s in result.slices] == [0, 1, 2]
    a, b, c = result.slices
    assert (a.pairs, b.pairs, c.pairs) == (1, 4, 0)
    assert (a.boundary_mae, b.boundary_mae, c.boundary_mae) == (1, 4 / 5, None)
    assert a.non_interface_mae is b.non_interface_mae is None
    assert c.non_interface_mae == 9
    assert c.primary.mse == 81 and c.primary.ssim is not None
    assert c.signed_contrast_bias is c.boundary_contrast_error is None
    v = result.volume
    assert (v.boundary_voxels, v.pairs, v.non_interface_voxels) == (7, 5, 1)
    assert v.boundary_mae == 6 / 7 and v.non_interface_mae == 9
    assert v.contrast_absolute_sum == 18 and v.boundary_contrast_error == 18 / 5
    assert v.contrast_signed_sum == -14 and v.signed_contrast_bias == -14 / 5


def test_strict_json_preserves_missing_and_infinite_results():
    reference, labels = _ramp()
    context = Evaluation(reference, labels)
    identity = context.measure(reference)
    changed = context.measure(reference + 1)
    controls = compare_controls(
        [identity.to_record("n01-U"), changed.to_record("n01-N1")]
    )
    text = results_json([identity, controls, Change(None, None)])
    assert "Infinity" not in text and "NaN" not in text
    result, comparisons, missing = json.loads(text)
    assert result["volume"]["primary"]["psnr"] == "+inf"
    assert result["slices"][0]["primary"]["mse"] == 0
    assert comparisons[0]["changes"]["primary_psnr"]["delta"] == "-inf"
    assert missing == {"delta": "NA", "direction": "NA"}
    with pytest.raises(ValueError):
        results_json(float("nan"))
    with pytest.raises(ValueError, match="ID"):
        identity.to_record("n01-unknown")

"""Synthetic verification of the checks applied to each authorised pilot cell."""

import json
from dataclasses import replace

import numpy as np
import pytest

from mri_denoising import pilot_checks
from mri_denoising.metrics import Evaluation
from mri_denoising.pilot_checks import check_measurements
from mri_denoising.regions import build_regions


@pytest.fixture
def sample():
    ref = np.arange(3 * 15 * 17, dtype=np.float64).reshape(3, 15, 17)
    labels = np.zeros_like(ref, dtype=np.uint8)
    labels[0, 7, 7:10] = [3, 2, 3]  # Shared grey endpoint.
    labels[1, 7, 8] = 2
    labels[1, 4, 8] = 2  # Excluded SSIM centre.
    image = ref.copy()
    image[0, 7, 7:10] += [2, 1, -4]  # Signed residual contrasts of +1 and -5.
    image[1, 7, 8] -= 3
    image[1, 4, 8] += 4
    regions = build_regions(labels)
    result = Evaluation(ref, labels, regions).measure(image)
    return ref, image, regions, result


def test_independent_reductions_and_window_checks(sample):
    ref, image, regions, result = sample
    for a in (ref, image, *regions.masks().values(), regions.pairs):
        a.setflags(write=False)
    evidence = check_measurements(*sample, (0, 1, 2))
    assert json.loads(json.dumps(evidence, allow_nan=False)) == evidence
    assert evidence["counts"] == {
        "tissue_voxels": 5,
        "whole_voxels": 765,
        "boundary_voxels": 3,
        "non_interface_voxels": 2,
        "pairs": 2,
        "tissue_centres": 4,
        "whole_centres": 105,
    }
    assert evidence["slices_verified"] == 3
    assert evidence["empty_slices"]["pairs"] == 2
    assert evidence["empty_slices"]["tissue_centres"] == 1
    assert evidence["bias_bound_verified"]
    for name, expected in {
        "tissue_mse": 46 / 5,
        "boundary_mae": 7 / 3,
        "non_interface_mae": 7 / 2,
        "boundary_contrast_error": 3,
        "signed_contrast_bias": -2,
    }.items():
        assert evidence["direct_checks"][name] == {
            "measured": expected,
            "independent": expected,
            "absolute_difference": 0,
        }
    windows = evidence["ssim_windows"]
    assert [w["centre_region"] for w in windows] == ["boundary", "combined", "whole"]
    for z, window in enumerate(windows):
        assert window["index_zyx"] == [z, 7, 8]
        assert window["absolute_difference"] <= 1e-12
    assert result.slices[2].secondary.psnr == np.inf


def test_verification_detects_different_volume_even_when_counts_match(sample):
    ref, image, regions, result = sample
    image[0, 7, 7] += 1
    with pytest.raises(ValueError, match="tissue MSE"):
        check_measurements(ref, image, regions, result, (0, 1, 2))


def test_residual_contrasts_detect_wrong_bias_sign_with_same_absolute_errors(sample):
    ref, image, regions, result = sample
    # Negating all residuals preserves MSE, MAE and absolute contrast error.
    reversed_errors = ref - (image - ref)
    with pytest.raises(ValueError, match="signed bias mismatch"):
        check_measurements(ref, reversed_errors, regions, result, (0, 1, 2))


@pytest.mark.parametrize(
    "corrupt,reason",
    [
        (lambda r: replace(r, data_range=42), "reference range"),
        (lambda r: replace(r, slices=r.slices[:-1]), "Incomplete"),
        (lambda r: replace(r, slices=r.slices[::-1]), "slice order"),
        (lambda r: replace(r, volume=replace(r.volume, pairs=3)), "Denominator"),
        (
            lambda r: replace(
                r,
                volume=replace(r.volume, primary=replace(r.volume.primary, centres=5)),
            ),
            "Denominator",
        ),
        (
            lambda r: replace(
                r,
                volume=replace(
                    r.volume, secondary=replace(r.volume.secondary, centres=106)
                ),
            ),
            "Denominator",
        ),
        (
            lambda r: replace(
                r, slices=(*r.slices[:2], replace(r.slices[2], boundary_mae=0))
            ),
            "boundary MAE",
        ),
        (
            lambda r: replace(
                r,
                slices=(
                    *r.slices[:2],
                    replace(r.slices[2], primary=replace(r.slices[2].primary, ssim=0)),
                ),
            ),
            "SSIM",
        ),
        (
            lambda r: replace(
                r,
                volume=replace(r.volume, signed_contrast_bias=4, contrast_signed_sum=8),
            ),
            "bias bound",
        ),
        (
            lambda r: replace(
                r, volume=replace(r.volume, primary=replace(r.volume.primary, psnr=0))
            ),
            "PSNR",
        ),
        (
            lambda r: replace(
                r,
                volume=replace(
                    r.volume, primary=replace(r.volume.primary, ssim=0, ssim_sum=0)
                ),
            ),
            "pooled SSIM",
        ),
        (
            lambda r: replace(
                r, volume=replace(r.volume, contrast_absolute_sum=np.nan)
            ),
            "Invalid contrast error",
        ),
    ],
)
def test_reject_inconsistent_measurements(sample, corrupt, reason):
    ref, image, regions, result = sample
    with pytest.raises(ValueError, match=reason):
        check_measurements(ref, image, regions, corrupt(result), (0, 1, 2))


def test_wrong_window_pixel_detected_even_when_summary_means_preserved(
    sample, monkeypatch
):
    original = pilot_checks.structural_similarity

    def swap(*args, **kwargs):
        scalar, full = original(*args, **kwargs)
        full[7, 7], full[7, 8] = full[7, 8], full[7, 7]
        return scalar, full

    monkeypatch.setattr(pilot_checks, "structural_similarity", swap)
    with pytest.raises(ValueError, match="SSIM window"):
        check_measurements(*sample, (0,))


@pytest.mark.parametrize("indices", [(), (-1,), (1, 1), (3,)])
def test_invalid_inspection_planes(sample, indices):
    with pytest.raises(ValueError, match="inspection planes"):
        check_measurements(*sample, indices)

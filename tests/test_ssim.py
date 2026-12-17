"""Independent SSIM checks on small synthetic planes and analytical geometry."""

from unittest.mock import patch

import numpy as np
import pytest
from skimage import metrics

from mri_denoising.metrics import Evaluation, valid_centre_count

SSIM_SETTINGS = {
    "gaussian_weights": True,
    "sigma": 1.5,
    "win_size": None,
    "use_sample_covariance": False,
    "K1": 0.01,
    "K2": 0.03,
    "channel_axis": None,
    "full": True,
}


def _direct_window_ssim(x, y, data_range):
    """Use centred population moments and direct 2D weights, without convolution."""
    row, col = np.mgrid[-5:6, -5:6]
    weights = np.exp(-(row**2 + col**2) / (2 * 1.5**2))
    weights /= weights.sum()
    mx, my = (weights * x).sum(), (weights * y).sum()
    vx = (weights * (x - mx) ** 2).sum()
    vy = (weights * (y - my) ** 2).sum()
    cov = (weights * (x - mx) * (y - my)).sum()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return (2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))


def test_unmasked_window_and_whole_image_scalar():
    row, col = np.indices((15, 17), dtype=np.float64)
    reference = (10 * row + col)[None]
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[0, 7, 8] = 2
    evaluated = reference.copy()
    evaluated[0, 7, 9] += 40  # Only the background neighbour changes.
    result = Evaluation(reference, labels).measure(evaluated)
    window = np.s_[0, 2:13, 3:14]
    expected = _direct_window_ssim(reference[window], evaluated[window], 156)
    scalar, full_map = metrics.structural_similarity(
        reference[0], evaluated[0], data_range=156, **SSIM_SETTINGS
    )
    assert expected < 1
    assert full_map[7, 8] == pytest.approx(expected, abs=1e-12)
    for summary in (result.slices[0], result.volume):
        assert summary.primary.centres == 1
        assert summary.primary.ssim == pytest.approx(expected, abs=1e-12)
        assert summary.secondary.centres == 35
        assert summary.secondary.ssim_sum == pytest.approx(
            full_map[5:-5, 5:-5].sum(), abs=1e-12
        )
        assert summary.secondary.ssim == pytest.approx(scalar, abs=1e-12)


def test_fixed_volume_range_and_pooling_by_eligible_centres():
    plane = np.arange(13 * 15, dtype=np.float64).reshape(13, 15)
    reference = np.stack([plane, plane + 200])
    evaluated = reference.copy()
    evaluated[1] += 400  # Outside the reference range. Clipping would change SSIM.
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[0, 6, 7] = 2
    labels[1, [5, 7, 7], [5, 9, 5]] = 3  # Three valid corners.
    labels[1, [4, 8, 6, 6], [7, 7, 4, 10]] = 2  # Just inside each excluded edge.
    context = Evaluation(reference, labels)
    assert context.data_range == 394
    with patch.object(
        metrics, "structural_similarity", wraps=metrics.structural_similarity
    ) as ssim:
        result = context.measure(evaluated)
    assert ssim.call_count == 2
    for z, call in enumerate(ssim.call_args_list):
        assert call.kwargs == dict(SSIM_SETTINGS, data_range=394)
        np.testing.assert_array_equal(call.args[0], reference[z], strict=True)
        np.testing.assert_array_equal(call.args[1], evaluated[z], strict=True)

    scalar, full_map = metrics.structural_similarity(
        reference[1], evaluated[1], data_range=394, **SSIM_SETTINGS
    )
    second_sum = full_map[5, 5] + full_map[7, 9] + full_map[7, 5]
    first, second = result.slices
    pooled = result.volume
    assert (first.primary.centres, second.primary.centres, pooled.primary.centres) == (
        1,
        3,
        4,
    )
    assert first.primary.ssim == pytest.approx(1, abs=1e-12)
    assert second.primary.ssim == pytest.approx(second_sum / 3, abs=1e-12)
    assert pooled.primary.ssim_sum == pytest.approx(1 + second_sum, abs=1e-12)
    assert pooled.primary.ssim == pytest.approx((1 + second_sum) / 4, abs=1e-12)
    assert pooled.primary.ssim != pytest.approx((1 + second.primary.ssim) / 2)
    assert second.secondary.ssim == pytest.approx(scalar, abs=1e-12)
    assert pooled.secondary.centres == 30
    assert pooled.secondary.ssim == pytest.approx((1 + scalar) / 2, abs=1e-12)


def test_tissue_on_perimeter_leaves_whole_image_and_other_slice_eligible():
    reference = np.arange(242, dtype=np.float64).reshape(2, 11, 11)
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[0, 5, 4] = 2
    labels[1, 5, 5] = 3
    result = Evaluation(reference, labels).measure(reference)
    empty = result.slices[0]
    assert empty.primary.centres == 0 and empty.primary.ssim_sum == 0
    assert empty.primary.ssim is None
    assert empty.primary.mse == 0
    assert empty.secondary.centres == 1 and empty.secondary.ssim == 1
    assert result.volume.primary.centres == 1 and result.volume.primary.ssim == 1


@pytest.mark.parametrize("shape", [(1, 10, 17), (1, 15, 9), (1, 10, 10)])
def test_plane_too_small_for_a_window(shape):
    reference = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    labels = np.full(shape, 2, dtype=np.uint8)
    result = Evaluation(reference, labels).measure(reference)
    assert valid_centre_count(shape) == 0
    for summary in (result.slices[0], result.volume):
        for region in (summary.primary, summary.secondary):
            assert region.centres == 0 and region.ssim_sum == 0
            assert region.ssim is None and region.mse == 0


def test_analytical_native_grid_counts_without_images():
    assert valid_centre_count((217, 181)) == 207 * 171 == 35_397
    assert valid_centre_count((181, 217, 181)) == 181 * 35_397 == 6_406_857


@pytest.mark.parametrize(
    "shape", [(11,), (1, 2, 3, 4), (0, 13), (13, -1), (13.5, 11), (True, 13, 11)]
)
def test_invalid_centre_count_geometry(shape):
    with pytest.raises((TypeError, ValueError)):
        valid_centre_count(shape)


@pytest.mark.parametrize(
    "scalar,full_map",
    [
        (np.inf, np.ones((11, 11))),
        (1, np.full((11, 11), np.nan)),
        (1, np.ones((11, 12))),
    ],
)
def test_unexpected_library_output_is_rejected(scalar, full_map):
    reference = np.arange(121, dtype=np.float64).reshape(1, 11, 11)
    context = Evaluation(reference, np.full(reference.shape, 2, dtype=np.uint8))
    with patch.object(
        metrics, "structural_similarity", return_value=(scalar, full_map)
    ):
        with pytest.raises(FloatingPointError, match="SSIM"):
            context.measure(reference)

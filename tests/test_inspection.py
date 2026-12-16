"""World-coordinate inspection checks on synthetic arrays only."""

import numpy as np
import pytest

from mri_denoising.inspection import extract_views, make_figures


def test_reproducible_views_with_permutations_and_reversals():
    # Asymmetric shape and unique values reveal accidental transposes or flips.
    ras = np.arange(5 * 7 * 9).reshape(5, 7, 9)
    standard = np.eye(4)
    standard[:3, 3] = [-3, -20, 15]
    native = ras.transpose(2, 0, 1)[::-1, :, ::-1]
    affine = np.array([[0, 1, 0, -3], [0, 0, -1, -14], [-1, 0, 0, 23], [0, 0, 0, 1]])
    expected = ras[:, :, 5].T, ras[:, 2, :].T, ras[3, :, :].T
    for data, grid in [(native, affine), (ras, standard)]:
        for actual, view in zip(extract_views(data, grid), expected, strict=True):
            np.testing.assert_array_equal(actual, view)
            assert np.shares_memory(actual, data)


@pytest.mark.parametrize(
    ("x", "message"), [(1, "outside the volume"), (-0.5, "voxel centre")]
)
def test_no_off_grid_or_interpolated_views(x, message):
    affine = np.eye(4)
    affine[:3, 3] = [x, -18, 20]
    with pytest.raises(ValueError, match=message):
        extract_views(np.zeros((3, 3, 3)), affine)


def test_partial_series_is_rejected(tmp_path):
    data = np.zeros((3, 3, 3))
    with pytest.raises(ValueError, match="pilot pair"):
        make_figures({0: data, 1: data, 5: data}, data, np.eye(4), tmp_path)

"""Synthetic checks on filter selection, intensities and axial isolation."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage
from skimage import restoration

from mri_denoising.filters import filter_slice, filter_volume

CODES = ("U", "G1", "G2", "M1", "M2", "N1", "N2")


def synthetic_planes():
    """Distinct non-square planes make swaps and source mutation visible."""
    rows, cols = np.indices((17, 23))
    rng = np.random.default_rng(42)
    return np.stack(
        [
            np.where(rows < 8, 0.0, 750.5),
            np.where(cols < 11, 500.0, 560.0),
            12.5 * rows + 0.25 * cols - 20,
            320.0 + 50 * ((rows + cols) % 2),
            900.0 + 35 * ((rows % 6 < 3) & (cols % 7 < 4)),
            650.0 + rng.normal(0, 14, size=rows.shape),
        ]
    )


@pytest.mark.parametrize("code", CODES)
def test_independent_planes_and_repeatability(code):
    volume = synthetic_planes()
    original = volume.copy()
    expected = np.stack([filter_slice(plane, code) for plane in volume])
    actual = filter_volume(volume, code)
    assert actual.dtype == np.float64 and actual.shape == volume.shape
    assert np.isfinite(actual).all()
    assert not np.shares_memory(volume, actual)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(filter_volume(volume, code), actual, strict=True)
    np.testing.assert_array_equal(volume, original, strict=True)

    changed = volume.copy()
    changed[2] = 1050.25
    second = filter_volume(changed, code)
    assert not np.array_equal(second[2], actual[2])
    others = np.arange(len(volume)) != 2
    np.testing.assert_array_equal(second[others], actual[others], strict=True)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("level", [0.0, 1200.25, -370.5])
def test_constant_native_scale(code, level):
    image = np.full((19, 23), level)
    image.setflags(write=False)
    result = filter_slice(image, code)
    # Normalising weighted sums entails several hundred floating operations.
    np.testing.assert_allclose(result, image, rtol=1e-12, atol=0)
    assert not np.shares_memory(result, image)
    assert np.all(image == level)


@pytest.mark.parametrize("code", CODES)
def test_noncontiguous_input_and_small_volumes(code):
    image = synthetic_planes()[-1, ::2, ::-2]
    original = image.copy()
    result = filter_slice(image, code)
    np.testing.assert_array_equal(result, filter_slice(original, code))
    np.testing.assert_array_equal(image, original)
    for shape in ((1, 1, 5), (2, 4, 1), (1, 1, 1)):
        small = np.full(shape, 680.75)
        output = filter_volume(small, code)
        assert output.shape == shape
        np.testing.assert_allclose(output, small, rtol=1e-12)


def test_control_is_an_independent_copy():
    volume = synthetic_planes()
    for function, data in [(filter_slice, volume[0]), (filter_volume, volume)]:
        before = data.copy()
        result = function(data, "U")
        np.testing.assert_array_equal(result, before, strict=True)
        result.fill(-99)
        np.testing.assert_array_equal(data, before, strict=True)


@pytest.mark.parametrize("code,sigma,radius", [("G1", 0.5, 2), ("G2", 1.0, 4)])
def test_gaussian_discrete_kernel_and_edge_reflection(code, sigma, radius):
    # Normalise the analytical 2D samples directly, independently of SciPy.
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    impulse = np.zeros((21, 21))
    impulse[10, 10] = 1000
    interior = filter_slice(impulse, code)
    expected = np.zeros_like(impulse)
    indices = slice(10 - radius, 11 + radius)
    expected[indices, indices] = 1000 * kernel
    np.testing.assert_allclose(interior, expected, rtol=1e-13, atol=0)
    assert 0 < interior[10, 11] < interior[10, 10] < 1000

    # Half-sample reflection repeats the top-left corner at (-1, 0),
    # (0, -1) and (-1, -1). A mirror about the pixel centre would not.
    corner = np.zeros_like(impulse)
    corner[0, 0] = 1000
    block = slice(radius - 1, radius + 1)
    result = filter_slice(corner, code)
    assert result[0, 0] == pytest.approx(1000 * kernel[block, block].sum(), rel=1e-13)
    assert result[-1, -1] == 0


@pytest.mark.parametrize("code,centre,corner", [("M1", 5, 1), ("M2", 0, 10)])
def test_median_hand_counts_and_edges(code, centre, corner):
    image = np.zeros((9, 9))
    image[3:6, 3:6] = np.arange(1, 10).reshape(3, 3)
    # Middle of 1..9 is 5. Including the outer ring adds sixteen zeros.
    assert filter_slice(image, code)[4, 4] == centre
    rows, cols = np.indices((7, 7))
    ramp = 10.0 * rows + cols
    result = filter_slice(ramp, code)
    assert result[3, 3] == 33
    # Reflected corner indices per axis are [0,0,1] or [1,0,0,1,2].
    # The middle of the nine values is 1, and of the 25 values is 10.
    assert result[0, 0] == corner
    image.fill(600.5)
    image[4, 4] = 12000
    np.testing.assert_array_equal(filter_slice(image, code), np.full_like(image, 600.5))


@pytest.mark.parametrize(
    "code,library,operation",
    [
        ("G1", ndimage, "gaussian_filter"),
        ("M1", ndimage, "median_filter"),
        ("N1", restoration, "denoise_nl_means"),
        ("N2", restoration, "denoise_nl_means"),
    ],
)
def test_library_receives_only_private_plane_and_settings(code, library, operation):
    volume = synthetic_planes()[:3]
    with patch.object(library, operation, wraps=getattr(library, operation)) as call:
        filter_volume(volume, code)
    assert call.call_count == len(volume)
    for plane, invocation in zip(volume, call.call_args_list, strict=True):
        (received,) = invocation.args
        assert not np.shares_memory(received, volume)
        np.testing.assert_array_equal(received, plane, strict=True)
        if code.startswith("N"):
            assert invocation.kwargs == dict(
                patch_size=5,
                patch_distance=6,
                fast_mode=True,
                sigma=0,
                h=20 if code == "N1" else 40,
                preserve_range=True,
                channel_axis=None,
            )
        elif code == "G1":
            assert invocation.kwargs == dict(
                sigma=0.5, order=0, truncate=4.0, mode="reflect"
            )
        else:
            assert invocation.kwargs == dict(size=[3, 3], origin=0, mode="reflect")


@pytest.mark.parametrize("code", ["", "G3", "gaussian", "n01-G1", "N1 ", 1, None, []])
def test_unknown_code(code):
    with pytest.raises(ValueError, match="identifier"):
        filter_slice(np.ones((3, 5)), code)
    with pytest.raises(ValueError, match="identifier"):
        filter_volume(np.zeros((2, 3, 5)), code)


@pytest.mark.parametrize(
    "extra", ["reference", "labels", "mask", "pairs", "data_range"]
)
def test_no_evaluation_arguments(extra):
    with pytest.raises(TypeError):
        filter_slice(np.zeros((5, 7)), "G1", **{extra: 1})
    with pytest.raises(TypeError):
        filter_volume(np.zeros((3, 5, 7)), "G1", **{extra: 1})


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [[1.0]],
        np.ma.array([[1.0]], mask=True),
        np.array([["x"]]),
        np.ones((2, 3), dtype=object),
        np.ones((2, 3), dtype=complex),
        np.ones((2, 3), dtype=np.float32),
        np.ones((2, 3), dtype=np.uint8),
        np.ones((2, 3), dtype=bool),
    ],
)
def test_invalid_input_types(bad):
    with pytest.raises(TypeError):
        filter_slice(bad, "U")


@pytest.mark.parametrize("shape", [(0, 1), (1, 0), (4,), (2, 3, 4), (2, 2, 2, 2)])
def test_wrong_dimensions(shape):
    with pytest.raises(ValueError):
        filter_slice(np.empty(shape), "G2")
    with pytest.raises(ValueError):
        filter_volume(np.empty((1, *shape)), "M2")


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_rejected_before_filtering(invalid):
    data = np.zeros((2, 7, 5))
    data[1, 0, 0] = invalid
    with patch.object(ndimage, "gaussian_filter") as operation:
        with pytest.raises(ValueError, match="finite"):
            filter_volume(data, "G1")
        operation.assert_not_called()
    with pytest.raises(ValueError, match="finite"):
        filter_slice(data[1], "U")


@pytest.mark.parametrize(
    "output,error",
    [
        (np.zeros((4, 5)), ValueError),
        (np.zeros((5, 4), dtype=np.float32), TypeError),
        (np.full((5, 4), np.nan), ValueError),
        (np.zeros((5, 4)), ValueError),
    ],
)
def test_unexpected_library_results(output, error):
    with patch.object(ndimage, "gaussian_filter", return_value=output):
        with pytest.raises(error):
            filter_slice(np.full((5, 4), 800.0), "G1")

"""Classical filters for finite, decoded float64 planes in native order."""

import numpy as np
from scipy import ndimage
from skimage import restoration

from .filter_config import FilterSpec, load_filters


def _select(code: str) -> FilterSpec:
    filters = load_filters()
    if not isinstance(code, str) or code not in filters:
        raise ValueError(f"Unknown filter identifier {code!r}")
    return filters[code]


def _check_image(image: np.ndarray, ndim: int) -> None:
    if not isinstance(image, np.ndarray) or np.ma.isMaskedArray(image):
        raise TypeError("Expected an unmasked NumPy array")
    if image.ndim != ndim or not image.size:
        raise ValueError(f"Expected a nonempty {ndim}D array")
    if image.dtype != np.float64:
        raise TypeError("Expected decoded float64 intensities")
    if not np.isfinite(image).all():
        raise ValueError("Expected finite intensities")


def _apply_plane(image: np.ndarray, spec: FilterSpec) -> np.ndarray:
    """Give the selected library only a private, contiguous, single plane."""
    plane = np.array(image, copy=True, order="C")
    if spec.method == "unfiltered":
        return plane
    if spec.method == "gaussian":
        result = ndimage.gaussian_filter(plane, **spec.parameters)
    elif spec.method == "median":
        result = ndimage.median_filter(plane, **spec.parameters)
    elif spec.method == "nlm":
        result = restoration.denoise_nl_means(plane, **spec.parameters)
        # Fast NLM squeezes singleton spatial axes along with the channel.
        if 1 in image.shape and result.shape == image.squeeze().shape:
            result = result.reshape(image.shape)
    else:
        raise ValueError(f"Unsupported filter {spec.method!r}")

    _check_image(result, 2)
    if result.shape != image.shape:
        raise ValueError("Filter changed the plane shape")
    # These operations are weighted averages or order statistics. Allow
    # roundoff at the endpoints, but never clamp an unexpected result.
    low, high = image.min(), image.max()
    slack = 1e-12 * max(1.0, abs(low), abs(high))
    if result.min() < low - slack or result.max() > high + slack:
        raise ValueError("Filter output outside the input intensity range")
    return result


def filter_slice(image: np.ndarray, code: str) -> np.ndarray:
    """Filter one (row, column) plane. U returns a separate unchanged copy."""
    _check_image(image, 2)
    return _apply_plane(image, _select(code))


def filter_volume(volume: np.ndarray, code: str) -> np.ndarray:
    """Filter each native (z, y, x) plane independently, retaining axis order.

    Axis 0 must already be verified as axial by the caller. An array alone
    cannot establish a physical orientation. No file or metadata is read
    from the input volume.
    """
    _check_image(volume, 3)
    spec = _select(code)
    output = np.empty(volume.shape, dtype=np.float64)
    for k, plane in enumerate(volume):
        output[k] = _apply_plane(plane, spec)
    return output

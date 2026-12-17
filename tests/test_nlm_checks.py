"""Probe the locked fast kernel at one interior pixel, without another denoiser."""

from struct import pack, unpack

import numpy as np
import pytest

from mri_denoising.filters import filter_slice
from mri_denoising.nlm_checks import CASES, probe_image

SETTINGS = [("N1", 20), ("N2", 40)]


def _weight(distance):
    """Independent binary64 decoding of the tagged _shared/fast_exp.h rule."""
    # The header truncates the product towards zero before adding its bias.
    high = int(-1512775.3951951856938 * distance) + 1072632447
    return unpack(">d", pack(">II", high, 0))[0]


@pytest.mark.parametrize("code,h", SETTINGS)
@pytest.mark.parametrize("case", CASES)
def test_sparse_centre_predictions(code, h, case):
    """Count the affected search centres geometrically, including the self term."""
    image = probe_image(code, case)
    points = {
        "left": {(20, 14): h, (20, 12): 12 * h},
        "right": {(20, 26): h, (20, 28): 12 * h},
        "up": {(14, 20): h, (12, 20): 12 * h},
        "down": {(26, 20): h, (28, 20): 12 * h},
        "10h": {(20, 26): 10 * h},
        "12h": {(20, 26): 12 * h},
    }
    assert {tuple(p): image[tuple(p)] for p in np.argwhere(image)} == points[case]
    assert not image[18:23, 18:23].any()
    value = filter_slice(image, code)[20, 20]

    # 13 x 13 search centres. For a spike at column 14, only columns
    # 14 and 15 see it with offsets -1..2. Four rows see it in each.
    if case in ("left", "up"):
        w = _weight(1 / 25)
        expected = h * w / (161 * _weight(0) + 8 * w)
        assert value > 0  # A centred 5 x 5 would also see 12h and exclude h.
    elif case == "10h":
        # Column 26 is visible to columns 24..26 and four rows.
        w = _weight(100 / 25)
        expected = 10 * h * w / (157 * _weight(0) + 12 * w)
        assert value > 0  # Dividing by 16 would exceed the cutoff.
    else:
        # The only nonzero candidate has distance 145/25 or 144/25.
        assert value == 0
        return
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("code,h", SETTINGS)
def test_nearby_offsets_independently_on_both_axes(code, h):
    """A 12h marker beyond the search square can affect only patch weights."""
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            if (dr, dc) == (0, 0):
                continue  # Coincident spike is covered by the single 12h case.
            # Put the candidate on the search edge facing the marker.
            row = 20 + 6 * int(np.sign(dr))
            col = 20 if dr else 20 + 6 * int(np.sign(dc))
            marker = row + dr, col + dc
            assert max(abs(i - 20) for i in marker) > 6
            image = np.zeros((41, 41))
            image[row, col] = h
            image[marker] = 12 * h
            value = filter_slice(image, code)[20, 20]
            included = -1 <= dr <= 2 and -1 <= dc <= 2
            assert value == 0 if included else value > 0, (dr, dc, value)


@pytest.mark.parametrize("code,h", SETTINGS)
def test_distance_cutoff_includes_five(code, h):
    # Both large markers are one column beyond the last candidate.
    image = np.zeros((41, 41))
    image[20, 26] = 10 * h
    image[20, 27] = 5 * h  # (100 + 25) / 25 = 5
    assert filter_slice(image, code)[20, 20] > 0
    image[20, 27] = 6 * h  # (100 + 36) / 25 = 5.44
    assert filter_slice(image, code)[20, 20] == 0


def test_native_h_scale():
    # The same image gives different weights at h=20 and h=40.
    # Doubling intensities and h together must preserve relative weights.
    image = probe_image("N1", "10h")
    first = filter_slice(image, "N1")
    second = filter_slice(image, "N2")
    assert first[20, 20] != second[20, 20]
    np.testing.assert_allclose(filter_slice(2 * image, "N2"), 2 * first, rtol=1e-12)


@pytest.mark.parametrize("code,case", [("U", "left"), ("N1", "unknown")])
def test_invalid_probe(code, case):
    with pytest.raises(ValueError):
        probe_image(code, case)

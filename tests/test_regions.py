"""Hand-checked contacts on small native (z, y, x) label arrays."""

from dataclasses import replace

import numpy as np
import pytest

from mri_denoising.regions import build_regions, validate_regions


@pytest.mark.parametrize(
    ("planes", "contacts"),
    [
        pytest.param([[[2, 3]]], [((0, 0, 0), (0, 0, 1))], id="horizontal"),
        pytest.param([[[3], [2]]], [((0, 1, 0), (0, 0, 0))], id="vertical"),
        pytest.param([[[2, 0], [0, 3]]], [], id="diagonal-only"),
        pytest.param([[[2, 2], [2, 2]]], [], id="single-tissue"),
        pytest.param([[[0, 1, 4, 9]]], [], id="neither-tissue"),
        pytest.param([[[2, 0, 3]]], [], id="no-horizontal-wrap"),
        pytest.param([[[3], [0], [2]]], [], id="no-vertical-wrap"),
        pytest.param([[[0, 2], [3, 0]]], [], id="no-wrap-between-rows"),
        pytest.param([[[2]], [[3]]], [], id="cross-slice-only"),
        pytest.param([[[0, 2, 1, 3, 4, 2, 9, 3, 0]]], [], id="other-tissues"),
        pytest.param(
            [[[2, 3, 0, 3, 2]], [[0, 0, 2, 3, 3]]],
            [
                ((0, 0, 0), (0, 0, 1)),
                ((0, 0, 4), (0, 0, 3)),
                ((1, 0, 2), (1, 0, 3)),
            ],
            id="disconnected-edge-contacts",
        ),
        pytest.param(
            [[[1, 3, 0], [3, 2, 3], [0, 3, 4]]],
            [
                ((0, 1, 1), (0, 0, 1)),
                ((0, 1, 1), (0, 1, 0)),
                ((0, 1, 1), (0, 1, 2)),
                ((0, 1, 1), (0, 2, 1)),
            ],
            id="four-pairs-five-voxels",
        ),
    ],
)
def test_exact_pairs_and_boolean_masks(planes, contacts):
    labels = np.array(planes, dtype=np.uint8)
    original = labels.copy()
    regions = build_regions(labels)
    validate_regions(labels, regions)
    assert regions.pairs.shape == (len(contacts), 2, 3)
    assert regions.pairs.dtype.kind in "iu"
    pairs = {(tuple(g), tuple(w)) for g, w in regions.pairs}
    assert pairs == set(contacts)
    assert len(pairs) == len(regions.pairs)

    boundary = np.zeros(labels.shape, dtype=bool)
    for g, w in contacts:
        boundary[g] = boundary[w] = True
    gm, wm = labels == 2, labels == 3
    expected = {
        "gm": gm,
        "wm": wm,
        "combined": gm | wm,
        "boundary": boundary,
        "gm_boundary": boundary & gm,
        "wm_boundary": boundary & wm,
        "non_interface": (gm | wm) & ~boundary,
    }
    repeated = build_regions(labels)
    for name, mask in expected.items():
        np.testing.assert_array_equal(getattr(regions, name), mask, strict=True)
        np.testing.assert_array_equal(getattr(repeated, name), mask, strict=True)
    np.testing.assert_array_equal(repeated.pairs, regions.pairs, strict=True)
    np.testing.assert_array_equal(labels, original, strict=True)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reflect", [False, True])
def test_in_plane_rotation_and_reflection(turns, reflect):
    labels = np.array([[[2, 2, 3, 0], [3, 1, 3, 3]]])
    boundary = np.array([[[1, 1, 1, 0], [1, 0, 0, 0]]], dtype=bool)

    def transform(array):
        rotated = np.rot90(array, turns, axes=(1, 2))
        return rotated[:, :, ::-1] if reflect else rotated

    regions = build_regions(transform(labels))
    np.testing.assert_array_equal(regions.boundary, transform(boundary))
    assert len(regions.pairs) == 2


@pytest.mark.parametrize(
    "labels",
    [
        np.zeros((2, 3), dtype=int),
        np.zeros((1, 2, 3, 1), dtype=int),
        np.empty((1, 0, 2), dtype=int),
        np.array([[[True, False]]]),
        np.array([[[2.0, 3.0]]]),
        np.array([[[2, 2.5, 3]]]),
        np.array([[[2, np.nan, 3]]]),
        np.array([[[2, -1, 3]]]),
        np.array([[[2, 10, 3]]]),
    ],
)
def test_rejects_invalid_labels(labels):
    with pytest.raises(ValueError):
        build_regions(labels)


def test_validator_checks_pair_identity_even_if_endpoint_masks_are_correct():
    # Each corner participates twice. Removing one pair still leaves every
    # endpoint in the mask, so a check of mask membership alone would miss it.
    labels = np.array([[[2, 3], [3, 2]]])
    regions = build_regions(labels)
    pairs = regions.pairs
    assert len(pairs) == 4
    assert regions.boundary.all()
    duplicate = pairs.copy()
    duplicate[0] = duplicate[1]
    for bad_pairs in (pairs[1:], duplicate, pairs[:, ::-1]):
        with pytest.raises(ValueError):
            validate_regions(labels, replace(regions, pairs=bad_pairs))

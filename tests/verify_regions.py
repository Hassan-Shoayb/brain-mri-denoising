"""Opt-in validation on the verified local BrainWeb collection. No downloads."""

import numpy as np

from mri_denoising.anatomy import evaluate_anatomy, load_inputs
from mri_denoising.regions import axial_index, build_regions
from mri_denoising.volumes import EXPECTED_SHAPE


def test_native_brainweb_regions():
    reference, model = load_inputs()
    original = model.data.copy()
    np.testing.assert_array_equal(reference.affine, model.affine)
    assert model.data.shape == EXPECTED_SHAPE
    assert not model.data.flags.writeable
    regions, summary, rows = evaluate_anatomy(model)
    assert summary["total_voxels"] == 7_109_137
    assert len(rows) == 181
    assert [axial_index(model.affine, z, len(rows)) for z in (-10, 20, 50)] == [
        62,
        92,
        122,
    ]
    for row in rows:
        assert row["gm"] + row["wm"] == row["combined"]
        assert row["gm_boundary"] + row["wm_boundary"] == row["boundary"]
        assert row["boundary"] + row["non_interface"] == row["combined"]
        assert bool(row["pairs"]) == bool(row["boundary"])

    # Check the coordinates directly without assuming a boundary count.
    grey, white = regions.pairs[:, 0], regions.pairs[:, 1]
    assert np.all(original[tuple(grey.T)] == 2)
    assert np.all(original[tuple(white.T)] == 3)
    assert np.all(grey[:, 0] == white[:, 0])
    assert np.all(np.abs(grey - white).sum(axis=1) == 1)
    assert len(grey) == summary["totals"]["pairs"]
    repeated = build_regions(model.data)
    np.testing.assert_array_equal(regions.pairs, repeated.pairs, strict=True)
    for name, mask in regions.masks().items():
        np.testing.assert_array_equal(mask, getattr(repeated, name), strict=True)
    np.testing.assert_array_equal(model.data, original, strict=True)

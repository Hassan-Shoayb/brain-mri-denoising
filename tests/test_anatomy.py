"""Synthetic checks of native slice coordinates and local output formats."""

import csv
import json

import numpy as np
import pytest

from mri_denoising.anatomy import region_counts, save_counts, save_regions
from mri_denoising.regions import axial_index, build_regions
from mri_denoising.volumes import EXPECTED_AFFINE, Volume


@pytest.mark.parametrize(("z", "index"), [(-10, 62), (20, 92), (50, 122)])
def test_physical_slice_centre(z, index):
    assert axial_index(EXPECTED_AFFINE, z, 181) == index


@pytest.mark.parametrize("z", [-73, 20.5, 109])
def test_no_rounding_or_wrap_at_slice_edges(z):
    with pytest.raises(ValueError, match="slice centre"):
        axial_index(EXPECTED_AFFINE, z, 181)


def test_rejects_swapped_or_oblique_axes():
    oblique = EXPECTED_AFFINE.copy()
    oblique[2, 1] = 0.05
    for affine in (np.eye(4), oblique):
        with pytest.raises(ValueError, match="axial"):
            axial_index(affine, 20, 181)


def test_export_round_trip_with_empty_slice(tmp_path):
    labels = np.array([[[2, 3, 2]], [[2, 1, 3]]], dtype=np.uint8)
    dimensions = ("zspace", "yspace", "xspace")
    model = Volume(labels, EXPECTED_AFFINE, dimensions, "uint8", {})
    regions = build_regions(labels)
    summary, rows = region_counts(regions, model.affine)
    assert summary["totals"]["pairs"] == 2
    assert summary["totals"]["boundary"] == 3
    assert summary["boundary_percent_of_combined"] == 60
    assert summary["slices_without_boundary"] == 1
    assert [r["z_mm"] for r in rows] == [-72, -71]
    assert [r["non_interface"] for r in rows] == [0, 2]
    save_regions(tmp_path, regions, model)
    save_counts(tmp_path, summary, rows)
    with np.load(tmp_path / "regions.npz", allow_pickle=False) as saved:
        for name, mask in regions.masks().items():
            np.testing.assert_array_equal(saved[name], mask, strict=True)
        np.testing.assert_array_equal(saved["pairs"], regions.pairs, strict=True)
        np.testing.assert_array_equal(saved["affine"], model.affine)
        assert tuple(saved["dimensions"]) == dimensions
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    with (tmp_path / "slices.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {name: str(value) for name, value in row.items()} for row in rows
        ]


def test_no_combined_tissue_has_no_defined_percentage():
    regions = build_regions(np.zeros((2, 3, 4), dtype=np.uint8))
    summary, rows = region_counts(regions, EXPECTED_AFFINE)
    assert summary["boundary_percent_of_combined"] is None
    assert sum(row["pairs"] for row in rows) == 0

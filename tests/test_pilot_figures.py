"""Pilot display checks on synthetic arrays only."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from mri_denoising import pilot_figures as figures
from mri_denoising.regions import build_regions


def test_absolute_discrepancies_are_averaged_only_at_shared_endpoints():
    reference = np.array([[700.0, 500.0, 700.0, 0.0]])
    evaluated = np.array([[690.0, 500.0, 730.0, 5.0]])
    pairs = np.array([[[0, 1], [0, 0]], [[0, 1], [0, 2]]])
    values = figures._contact_map(reference, evaluated, pairs)
    np.testing.assert_array_equal(values.mask, [[False, False, False, True]])
    np.testing.assert_array_equal(values.compressed(), [10.0, 20.0, 30.0])


@pytest.fixture
def synthetic_views():
    # Build one synthetic plane, then expose the boundary as a read-only view.
    labels = np.zeros((1, 217, 181), dtype=np.uint8)
    labels[0, 73, 136:139] = [3, 2, 3]
    regions = build_regions(labels)
    regions.pairs[:, :, 0] = 92
    regions = replace(
        regions, boundary=np.broadcast_to(regions.boundary, (181, 217, 181))
    )
    views = {}
    for i, name in enumerate(figures.HEADINGS):
        planes = np.zeros((3, 217, 181))
        planes[1, 73, 136:139] = [700 - i, 500, 700 + 3 * i]
        planes[0, 0, 0] = 1_200
        planes.setflags(write=False)
        views[name] = planes
    return views, regions


def test_six_pilot_figures_and_display_metadata(tmp_path, synthetic_views, monkeypatch):
    views, regions = synthetic_views
    monkeypatch.setattr(figures, "DPI", 50)
    info = figures.make_figures(tmp_path, views, regions)
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    assert info["axial_indices"] == [62, 92, 122]
    assert info["z_mm"] == [-10, 20, 50]
    assert info["crop_rows_stop_exclusive"] == [44, 104]
    assert info["crop_columns_stop_exclusive"] == [108, 168]
    assert info["grayscale_range"] == [0.0, 1_200.0]
    assert info["absolute_error_range"] == [0.0, 21.0]
    assert info["displayed_contrast_error_range"] == [0.0, 21.0]
    assert len(info["files"]) == 6
    assert sorted(file.name for file in tmp_path.iterdir()) == info["files"]
    for name in info["files"]:
        with Image.open(tmp_path / name) as image:
            assert image.format == "PNG"
            assert image.info["Description"] == "PILOT — TECHNICAL VALIDATION ONLY"
            image.verify()
    with pytest.raises(FileExistsError):
        figures.make_figures(tmp_path, views, regions)


def test_reject_unapproved_or_misaligned_display_input(tmp_path, synthetic_views):
    views, regions = synthetic_views
    with pytest.raises(ValueError):
        figures.make_figures(tmp_path, views | {"n03-N1": views["n05-N1"]}, regions)
    with pytest.raises(ValueError):
        figures.make_figures(tmp_path, views | {"n05-U": views["n05-U"][:2]}, regions)
    assert not list(tmp_path.iterdir())

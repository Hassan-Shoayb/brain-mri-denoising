"""Exercise MINC decoding and geometry without downloading BrainWeb data."""

import gzip

import numpy as np
import pytest
from scipy.io import netcdf_file

from mri_denoising.volumes import load_minc, tissue_counts, validate_grid


def write_minc(tmp_path, *, labels=False, maximum=None, last=None):
    """Build two tiny planes with MINC 1 metadata and a reversed y axis."""
    source = tmp_path / "tiny.mnc"
    dims = ("zspace", "yspace", "xspace")
    with netcdf_file(source, "w") as file:
        for name, size, start, step in zip(
            dims, (2, 1, 4), (-3, 5, -7), (1, -2, 1), strict=True
        ):
            file.createDimension(name, size)
            axis = file.createVariable(name, "d", ())
            axis.units = b"mm"
            axis.spacing = b"regular__"
            axis.alignment = b"centre"
            axis.start = float(start)
            axis.step = float(step)

        image = file.createVariable("image", "b" if labels else "h", dims)
        image.complete = b"true_"
        image.signtype = b"unsigned" if labels else b"signed__"
        image.valid_range = np.array([0, 9 if labels else 4095], dtype=float)
        image[:] = [0, 2, 3, 9] if labels else [0, 1365, 2730, 4095]
        if last is not None:
            image[-1, 0, -1] = last

        scale_dims = () if labels else dims[:1]
        lo = file.createVariable("image-min", "d", scale_dims)
        hi = file.createVariable("image-max", "d", scale_dims)
        lo[...] = 0 if labels else [10, 100]
        hi[...] = 9 if labels else [40, 160]
        if maximum is not None:
            hi[...] = maximum

    archive = tmp_path / "tiny.mnc.gz"
    archive.write_bytes(gzip.compress(source.read_bytes()))
    return archive


def test_per_slice_scaling_and_physical_coordinates(tmp_path):
    volume = load_minc(write_minc(tmp_path))
    np.testing.assert_allclose(
        volume.data[:, 0], [[10, 20, 30, 40], [100, 120, 140, 160]]
    )
    np.testing.assert_array_equal(
        volume.affine, [[0, 0, 1, -7], [0, -2, 0, 5], [1, 0, 0, -3], [0, 0, 0, 1]]
    )
    info = volume.describe()
    assert info["orientation"] == ["S", "P", "R"]
    assert info["voxel_spacing_mm"] == [1, 2, 1]
    assert info["field_of_view_mm"] == [2, 2, 4]


def test_label_decoding_preserves_codes(tmp_path):
    volume = load_minc(write_minc(tmp_path, labels=True), labels=True)
    assert volume.data.dtype == np.uint8
    np.testing.assert_array_equal(volume.data[:, 0], [[0, 2, 3, 9]] * 2)
    np.testing.assert_array_equal(
        tissue_counts(volume.data), [2, 0, 2, 2, 0, 0, 0, 0, 0, 2]
    )


def test_rejects_label_rescaling(tmp_path):
    path = write_minc(tmp_path, labels=True, maximum=8)
    with pytest.raises(ValueError, match="tissue codes"):
        load_minc(path, labels=True)


@pytest.mark.parametrize("codes", [[2, 3, 2.5], [2, 3, 10], [2, 3, -1], [0, 2], [0, 3]])
def test_rejects_invalid_or_missing_categories(codes):
    with pytest.raises(ValueError):
        tissue_counts(np.array(codes).reshape(1, 1, -1))


@pytest.mark.parametrize("maximum", [np.nan, np.inf, -1])
def test_rejects_bad_scale(tmp_path, maximum):
    path = write_minc(tmp_path, maximum=maximum)
    with pytest.raises(ValueError, match="intensity scale"):
        load_minc(path)


def test_rejects_invalid_voxels_before_clipping(tmp_path):
    path = write_minc(tmp_path, last=4096)
    with pytest.raises(ValueError, match="outside MINC valid range"):
        load_minc(path)


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape"):
        validate_grid((2, 3, 4), np.eye(4), (4, 3, 2), np.eye(4))


@pytest.mark.parametrize(
    ("index", "value", "reason"),
    [((0, 0), -1, "orientation"), ((1, 3), 1, "origin"), ((2, 2), 2, "spacing")],
)
def test_same_shape_does_not_imply_alignment(index, value, reason):
    affine = np.eye(4)
    affine[index] = value
    with pytest.raises(ValueError, match=reason):
        validate_grid((2, 3, 4), affine, (2, 3, 4), np.eye(4))


def test_rejects_invalid_archives(tmp_path):
    path = write_minc(tmp_path)
    valid = path.read_bytes()
    path.write_bytes(valid[:-4])
    with pytest.raises(EOFError):
        load_minc(path)
    path.write_bytes(valid[:-8] + bytes(4) + valid[-4:])
    with pytest.raises(gzip.BadGzipFile):
        load_minc(path)
    path.write_bytes(gzip.compress(b"<html>error</html>"))
    with pytest.raises(ValueError, match="MINC 1"):
        load_minc(path)

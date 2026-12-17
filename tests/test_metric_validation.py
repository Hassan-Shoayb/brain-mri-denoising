"""Reject invalid numerical inputs before accepting synthetic measurements."""

from dataclasses import replace
from math import inf, nan
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from mri_denoising.filter_config import EXPERIMENT_CONFIG
from mri_denoising.metric_config import load_metric_config
from mri_denoising.metrics import Evaluation, psnr, reference_range
from mri_denoising.regions import build_regions, validate_regions


@pytest.fixture
def arrays():
    reference = np.arange(242, dtype=np.float64).reshape(2, 11, 11)
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[:, 5, 5:7] = [2, 3]
    return reference, labels, build_regions(labels)


def test_validate_once_and_snapshot_without_mutating_inputs(arrays):
    reference, labels, regions = arrays
    evaluated = reference + 3
    inputs = [reference, evaluated, labels, *regions.masks().values(), regions.pairs]
    copies = [a.copy() for a in inputs]
    with patch(
        "mri_denoising.metrics.validate_regions", wraps=validate_regions
    ) as validate:
        context = Evaluation(reference, labels, regions)
        first = context.measure(evaluated)
        assert context.measure(evaluated) == first
        assert context.measure(reference).volume.primary.mse == 0
        validate.assert_called_once()
    for original, copy in zip(inputs, copies, strict=True):
        np.testing.assert_array_equal(original, copy, strict=True)
        assert original.flags.writeable
    # Caller-side edits after validation cannot change an existing context.
    reference.fill(0)
    labels.fill(0)
    for mask in regions.masks().values():
        mask.fill(False)
    regions.pairs.fill(0)
    evaluated.setflags(write=False)
    assert context.measure(evaluated) == first
    assert not evaluated.flags.writeable


@pytest.mark.parametrize(
    "bad",
    [
        lambda x: x[0],
        lambda x: x[..., None],
        lambda x: x[:0],
        lambda x: x.astype(np.float32),
        lambda x: x.astype(int),
        lambda x: x.astype(complex),
        lambda x: x.tolist(),
        lambda x: np.ma.array(x),
        lambda x: np.full_like(x, nan),
        lambda x: np.full_like(x, inf),
        lambda x: np.full_like(x, -inf),
    ],
)
def test_invalid_images_on_either_side(arrays, bad):
    reference, labels, regions = arrays
    invalid = bad(reference)
    with pytest.raises((TypeError, ValueError)):
        Evaluation(invalid, labels, regions)
    with pytest.raises((TypeError, ValueError)):
        Evaluation(reference, labels, regions).measure(invalid)


def test_mismatched_shapes_and_invalid_labels(arrays):
    reference, labels, regions = arrays
    with pytest.raises(ValueError, match="shape"):
        Evaluation(reference, labels).measure(reference[:, :, :-1])
    for invalid in (labels[0], labels.astype(float), labels + 10, np.ma.array(labels)):
        with pytest.raises(ValueError):
            Evaluation(reference, invalid, regions)
    with pytest.raises(TypeError):
        Evaluation(reference, labels, {})


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda r: replace(r, gm=r.gm.astype(int)),
        lambda r: replace(r, combined=r.combined[:, :-1]),
        lambda r: replace(r, boundary=np.ma.array(r.boundary)),
        lambda r: replace(r, non_interface=~r.non_interface),
        lambda r: replace(r, wm=r.gm),
        lambda r: replace(r, gm_boundary=r.wm_boundary),
        lambda r: replace(r, boundary=r.boundary.tolist()),
    ],
)
def test_invalid_masks(arrays, corrupt):
    reference, labels, regions = arrays
    with pytest.raises((TypeError, ValueError)):
        Evaluation(reference, labels, corrupt(regions))


@pytest.mark.parametrize(
    "bad",
    [
        lambda p: p.astype(float),
        lambda p: p[:, 0],
        lambda p: p[::-1, ::-1],  # WM first
        lambda p: np.concatenate((p, p[:1])),
        lambda p: p[:1],  # missing a valid pair
        lambda p: p - [0, 0, 6],  # negative
        lambda p: p + [0, 0, 5],  # beyond last column
        lambda p: p + [[0, 0, 0], [0, 1, 0]],  # diagonal
        lambda p: np.stack([p[:, 0], p[::-1, 1]], axis=1),  # cross-slice
        lambda p: np.ma.array(p),
    ],
)
def test_invalid_coordinates(arrays, bad):
    reference, labels, regions = arrays
    with pytest.raises((TypeError, ValueError)):
        Evaluation(reference, labels, replace(regions, pairs=bad(regions.pairs)))


def test_prevalidated_pair_order_need_not_be_slice_order(arrays):
    reference, labels, regions = arrays
    evaluated = reference.copy()
    evaluated[:, 5, 6] += [2, -3]
    reverse = replace(regions, pairs=regions.pairs[::-1])
    result = Evaluation(reference, labels, reverse).measure(evaluated)
    assert [s.signed_contrast_bias for s in result.slices] == [2, -3]
    assert result == Evaluation(reference, labels).measure(evaluated)


@pytest.mark.parametrize("invalid", [0, -1, nan, inf, -inf, True, "1", None])
def test_range_must_be_valid_even_for_empty_region(invalid):
    with pytest.raises(ValueError):
        psnr(None, invalid)


@pytest.mark.parametrize("invalid", [-1, nan, inf, -inf, True, "0"])
def test_invalid_mse(invalid):
    with pytest.raises(ValueError):
        psnr(invalid, 100)


def test_unrepresentable_range_and_intensity_errors():
    for array in (np.ones((1, 2, 2)), np.array([[[-1e308, 1e308]]])):
        with pytest.raises(ValueError, match="range"):
            reference_range(array)
    reference = np.array([[[0.0, 1.0]]])
    context = Evaluation(reference, np.array([[[2, 3]]]))
    for value in (1e200, 1e-200):
        with pytest.raises(FloatingPointError):
            context.measure(np.array([[[value, 1.0]]]))


def test_psnr_logarithm_stays_finite_for_extreme_positive_ratios():
    assert psnr(None, 1) is None
    assert psnr(0, 1) == inf
    assert psnr(1e-300, 1e300) == pytest.approx(9000, abs=1e-12)
    assert psnr(1e300, 1e-300) == pytest.approx(-9000, abs=1e-12)
    assert psnr(1e-300, 1e-150) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize(
    "path,value",
    [
        ("protocol.revision", 1),
        ("regions.connectivity", "axial_eight"),
        ("regions.pair_order", ["wm", "gm"]),
        ("processing.axial_axis", 2),
        ("evaluation.data_range", "per_slice"),
        ("evaluation.pooling", "slice_means"),
        ("evaluation.empty_region", 0),
        ("evaluation.psnr.zero_mse_db", 0),
        ("evaluation.boundary_mae.unit_of_analysis", "pair"),
        ("evaluation.contrast.direction", "gm_minus_wm"),
        ("evaluation.contrast.boundary_contrast_error", "signed"),
        ("evaluation.ssim.kwargs.win_size", 11),
        ("evaluation.ssim.kwargs.sigma", 1.4),
        ("evaluation.ssim.kwargs.full", 1),
        ("evaluation.ssim.exclude_perimeter_pixels", 4),
        ("comparison.tie.atol", 1e-8),
        ("comparison.control", "M1"),
        ("expected_cells.filtered", 29),
        ("dataset.input_noise_percent", [1, 3, 5, 7]),
        ("matrix", {}),
    ],
)
def test_reject_configuration_drift(tmp_path, path, value):
    design = yaml.safe_load(EXPERIMENT_CONFIG.read_text())
    fields = path.split(".")
    parent = design
    for field in fields[:-1]:
        parent = parent[field]
    parent[fields[-1]] = value
    file = tmp_path / "changed.yaml"
    file.write_text(yaml.safe_dump(design))
    with pytest.raises(ValueError):
        load_metric_config(file)


def test_malformed_and_duplicate_yaml_keys(tmp_path):
    file = tmp_path / "bad.yaml"
    for text in ("[", "{}", "evaluation: 0\nevaluation: 1\n"):
        file.write_text(text)
        with pytest.raises(ValueError):
            load_metric_config(file)

"""Independent checks of each pilot cell, using preflight-validated geometry."""

import math

import numpy as np
from skimage.metrics import structural_similarity

from .metric_config import load_metric_config
from .metrics import Measurements, Summary
from .regions import Regions
from .volumes import EXPECTED_SHAPE


def _check(name, measured, expected):
    """Use the symmetric revision 2 tolerance, including near zero."""
    if expected is None or measured is None:
        matches = measured is expected
    else:
        matches = math.isclose(measured, expected, abs_tol=1e-12, rel_tol=1e-12)
    if not matches:
        raise ValueError(f"{name} mismatch: measured {measured}, expected {expected}")


def _evidence(name, measured, independent):
    _check(name, measured, independent)
    return {
        "measured": measured,
        "independent": independent,
        "absolute_difference": (
            None if independent is None else abs(measured - independent)
        ),
    }


def _counts(regions: Regions) -> dict[str, np.ndarray]:
    """Derive every denominator from the masks, contacts and valid interior."""
    depth, rows, cols = regions.combined.shape

    def per_plane(mask):
        return np.count_nonzero(mask, axis=(1, 2))

    return {
        "tissue_voxels": per_plane(regions.combined),
        "whole_voxels": np.full(depth, rows * cols),
        "tissue_centres": per_plane(regions.combined[:, 5:-5, 5:-5]),
        "whole_centres": np.full(depth, max(0, rows - 10) * max(0, cols - 10)),
        "boundary_voxels": per_plane(regions.boundary),
        "non_interface_voxels": per_plane(regions.non_interface),
        "pairs": np.bincount(regions.pairs[:, 0, 0], minlength=depth),
    }


def _check_summary(s: Summary, counts: dict, span: float):
    observed = {
        "tissue_voxels": s.primary.voxels,
        "whole_voxels": s.secondary.voxels,
        "tissue_centres": s.primary.centres,
        "whole_centres": s.secondary.centres,
        "boundary_voxels": s.boundary_voxels,
        "non_interface_voxels": s.non_interface_voxels,
        "pairs": s.pairs,
    }
    if observed != counts:
        raise ValueError(
            f"Denominator mismatch at index {s.index}: {observed} vs {counts}"
        )

    def check_mean(name, value, total, n):
        if not math.isfinite(total) or (not n and total != 0):
            raise ValueError(f"Invalid {name} sum at index {s.index}")
        _check(f"{name} at index {s.index}", value, total / n if n else None)

    for q in (s.primary, s.secondary):
        check_mean("SSIM", q.ssim, q.ssim_sum, q.centres)
        check_mean("MSE", q.mse, q.squared_error_sum, q.voxels)
        expected = None
        if q.voxels:
            expected = (
                math.inf if q.mse == 0 else 20 * math.log10(span / math.sqrt(q.mse))
            )
        _check(f"PSNR at index {s.index}", q.psnr, expected)

    check_mean(
        "boundary MAE", s.boundary_mae, s.boundary_absolute_sum, s.boundary_voxels
    )
    check_mean(
        "non-interface MAE",
        s.non_interface_mae,
        s.non_interface_absolute_sum,
        s.non_interface_voxels,
    )
    check_mean(
        "contrast error", s.boundary_contrast_error, s.contrast_absolute_sum, s.pairs
    )
    check_mean("signed bias", s.signed_contrast_bias, s.contrast_signed_sum, s.pairs)
    if s.pairs and abs(s.signed_contrast_bias) > s.boundary_contrast_error:
        _check(
            "signed bias bound", abs(s.signed_contrast_bias), s.boundary_contrast_error
        )


def _direct_checks(reference, evaluated, regions, volume):
    """Reduce complete arrays directly. Form contrasts from residuals at endpoints."""
    residual = evaluated - reference
    g, w = regions.pairs[:, 0], regions.pairs[:, 1]
    signed = residual[tuple(w.T)] - residual[tuple(g.T)]

    def verify(name, measured, samples):
        independent = float(samples.mean()) if samples.size else None
        return _evidence(name, measured, independent)

    return {
        "tissue_mse": verify(
            "tissue MSE", volume.primary.mse, np.square(residual[regions.combined])
        ),
        "whole_mse": verify(
            "whole-volume MSE", volume.secondary.mse, np.square(residual)
        ),
        "boundary_mae": verify(
            "boundary MAE", volume.boundary_mae, np.abs(residual[regions.boundary])
        ),
        "non_interface_mae": verify(
            "non-interface MAE",
            volume.non_interface_mae,
            np.abs(residual[regions.non_interface]),
        ),
        "boundary_contrast_error": verify(
            "contrast error", volume.boundary_contrast_error, np.abs(signed)
        ),
        "signed_contrast_bias": verify(
            "signed bias", volume.signed_contrast_bias, signed
        ),
    }


def _window_ssim(x, y, span):
    """Evaluate one 11 by 11 window with direct 2D weights and centred moments."""
    row, col = np.mgrid[-5:6, -5:6]
    weights = np.exp(-(row**2 + col**2) / (2 * 1.5**2))
    weights /= weights.sum()
    mx, my = (weights * x).sum(), (weights * y).sum()
    vx = (weights * (x - mx) ** 2).sum()
    vy = (weights * (y - my) ** 2).sum()
    cov = (weights * (x - mx) * (y - my)).sum()
    c1, c2 = (0.01 * span) ** 2, (0.03 * span) ** 2
    return float(
        (2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    )


def _centre(regions, z):
    """Prefer the closest eligible boundary centre, breaking ties in row-major order."""
    middle = np.array(regions.combined.shape[1:]) // 2
    for name in ("boundary", "combined"):
        candidates = np.argwhere(getattr(regions, name)[z, 5:-5, 5:-5]) + 5
        if len(candidates):
            squared = np.sum((candidates - middle) ** 2, axis=1)
            row, col = candidates[np.argmin(squared)]
            return name, int(row), int(col)
    return "whole", int(middle[0]), int(middle[1])


def _check_window(reference, evaluated, regions, result, z, kwargs):
    # Only summaries are retained by Evaluation. Recover the raw library map for
    # this plane and link it to the recorded slice means before checking a pixel.
    span = result.data_range
    scalar, full = structural_similarity(
        reference[z], evaluated[z], data_range=span, **kwargs
    )
    summary = result.slices[z]
    _check(f"whole SSIM on plane {z}", summary.secondary.ssim, scalar)
    interior = full[5:-5, 5:-5]
    tissue = interior[regions.combined[z, 5:-5, 5:-5]]
    if tissue.size:
        _check(f"tissue SSIM on plane {z}", summary.primary.ssim, tissue.mean())
    region, row, col = _centre(regions, z)
    window = np.s_[z, row - 5 : row + 6, col - 5 : col + 6]
    direct = _window_ssim(reference[window], evaluated[window], span)
    return {
        "index_zyx": [int(z), row, col],
        "centre_region": region,
        **_evidence(f"SSIM window on plane {z}", float(full[row, col]), direct),
    }


def check_measurements(
    reference: np.ndarray,
    evaluated: np.ndarray,
    regions: Regions,
    result: Measurements,
    indices: tuple[int, ...],
) -> dict:
    """Verify one cell and return numerical evidence for the local run manifest."""
    if reference.shape != evaluated.shape or reference.shape != regions.combined.shape:
        raise ValueError("Inconsistent array shapes")
    depth, rows, cols = reference.shape
    if (
        min(rows, cols) < 11
        or not indices
        or len(set(indices)) != len(indices)
        or any(z < 0 or z >= depth for z in indices)
    ):
        raise ValueError(
            "Expected distinct inspection planes with complete SSIM windows"
        )
    if (
        result.data_range != float(np.ptp(reference))
        or not math.isfinite(result.data_range)
        or result.data_range <= 0
    ):
        raise ValueError("Incorrect full reference range")
    if len(result.slices) != depth or result.volume.index is not None:
        raise ValueError("Incomplete slice or volume summaries")

    counts = _counts(regions)
    totals = {key: int(values.sum()) for key, values in counts.items()}
    if reference.shape == EXPECTED_SHAPE and totals["whole_centres"] != 6_406_857:
        raise ValueError("Unexpected native SSIM coverage")
    for z, summary in enumerate(result.slices):
        if summary.index != z:
            raise ValueError(f"Unexpected slice order at index {z}")
        _check_summary(
            summary, {k: int(v[z]) for k, v in counts.items()}, result.data_range
        )
    _check_summary(result.volume, totals, result.data_range)
    for region in ("primary", "secondary"):
        pooled = getattr(result.volume, region)
        planes = [getattr(s, region) for s in result.slices]
        _check(
            "pooled SSIM sum", pooled.ssim_sum, math.fsum(q.ssim_sum for q in planes)
        )
        _check(
            "pooled squared error",
            pooled.squared_error_sum,
            math.fsum(q.squared_error_sum for q in planes),
        )
    for name in (
        "boundary_absolute_sum",
        "non_interface_absolute_sum",
        "contrast_absolute_sum",
        "contrast_signed_sum",
    ):
        _check(
            name,
            getattr(result.volume, name),
            math.fsum(getattr(s, name) for s in result.slices),
        )

    kwargs = load_metric_config().ssim_kwargs
    return {
        "data_range": result.data_range,
        "counts": totals,
        "empty_slices": {k: int(np.count_nonzero(v == 0)) for k, v in counts.items()},
        "slices_verified": depth,
        "bias_bound_verified": True,
        "direct_checks": _direct_checks(reference, evaluated, regions, result.volume),
        "ssim_windows": [
            _check_window(reference, evaluated, regions, result, z, kwargs)
            for z in indices
        ],
    }

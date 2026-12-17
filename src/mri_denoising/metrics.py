"""Revision 2 numerical measurements on already aligned native (z, y, x) arrays."""

import json
import math
import sys
from dataclasses import asdict, dataclass, is_dataclass
from numbers import Integral, Real

import numpy as np
from skimage import metrics

from .comparisons import Record
from .metric_config import MetricConfig, load_metric_config
from .regions import Regions, build_regions, validate_regions


def _image(array: np.ndarray) -> None:
    if not isinstance(array, np.ndarray) or np.ma.isMaskedArray(array):
        raise TypeError("Expected an unmasked NumPy array")
    if array.ndim != 3 or not array.size:
        raise ValueError("Expected a nonempty 3D intensity volume")
    if array.dtype != np.float64:
        raise TypeError("Expected float64 intensities")
    if not np.isfinite(array).all():
        raise ValueError("Expected finite intensities")


def _finite(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite real number")
    return float(value)


def reference_range(reference: np.ndarray) -> float:
    """Derive L from the entire decoded volume, including background."""
    _image(reference)
    span = float(reference.max()) - float(reference.min())
    if not math.isfinite(span) or span <= 0:
        raise ValueError("Reference range must be finite and strictly positive")
    return span


def psnr(mse: float | None, data_range: float) -> float | None:
    """PSNR in dB from a pooled MSE and a fixed reference range."""
    span = _finite(data_range)
    if span <= 0:
        raise ValueError("Expected a positive reference range")
    if mse is None:
        return None
    error = _finite(mse)
    if error < 0:
        raise ValueError("MSE cannot be negative")
    if error == 0:
        return math.inf
    squared = span * span
    ratio = squared / error
    if math.isfinite(ratio) and min(squared, ratio) >= sys.float_info.min:
        return 10 * math.log10(ratio)
    # Avoid overflow or underflow in L²/MSE for extreme but finite inputs.
    return 10 * (2 * math.log10(span) - math.log10(error))


def valid_centre_count(shape: tuple[int, ...]) -> int:
    """Count complete axial SSIM windows using only plane or volume dimensions."""
    if len(shape) not in (2, 3) or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in shape
    ):
        raise ValueError("Expected two or three positive integer dimensions")
    border = 2 * load_metric_config().perimeter
    rows, cols = map(int, shape[-2:])
    planes = int(shape[0]) if len(shape) == 3 else 1
    return planes * max(0, rows - border) * max(0, cols - border)


@dataclass(frozen=True)
class Quality:
    """SSIM centres and squared-error voxels have different denominators."""

    voxels: int
    squared_error_sum: float
    mse: float | None
    psnr: float | None
    centres: int
    ssim_sum: float
    ssim: float | None


@dataclass(frozen=True)
class Summary:
    """Measurements for one plane or, when index is None, the whole volume."""

    index: int | None
    primary: Quality
    secondary: Quality
    boundary_voxels: int
    boundary_absolute_sum: float
    boundary_mae: float | None
    non_interface_voxels: int
    non_interface_absolute_sum: float
    non_interface_mae: float | None
    pairs: int
    contrast_absolute_sum: float
    contrast_signed_sum: float
    boundary_contrast_error: float | None
    signed_contrast_bias: float | None


@dataclass(frozen=True)
class Measurements:
    data_range: float
    slices: tuple[Summary, ...]
    volume: Summary

    def to_record(self, evaluation_id: str) -> Record:
        """Attach a matrix ID to the pooled measurements for paired comparisons."""
        for noise, row in load_metric_config().matrix.items():
            for method, key in row.items():
                if key == evaluation_id:
                    v = self.volume
                    return Record(
                        key,
                        noise,
                        method,
                        primary_psnr=v.primary.psnr,
                        primary_ssim=v.primary.ssim,
                        secondary_psnr=v.secondary.psnr,
                        secondary_ssim=v.secondary.ssim,
                        boundary_contrast_error=v.boundary_contrast_error,
                        boundary_mae=v.boundary_mae,
                        non_interface_mae=v.non_interface_mae,
                        signed_contrast_bias=v.signed_contrast_bias,
                        data_range=self.data_range,
                    )
        raise ValueError("Unknown evaluation ID")


def results_json(results) -> str:
    """Encode measurements and comparisons as strict JSON without writing files."""

    def explicit(value):
        if is_dataclass(value):
            return explicit(asdict(value))
        if isinstance(value, dict):
            return {key: explicit(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [explicit(item) for item in value]
        if value is None:
            return "NA"
        if isinstance(value, Real) and math.isinf(value):
            return "+inf" if value > 0 else "-inf"
        return value

    return json.dumps(explicit(results), allow_nan=False)


def _mean(total, count):
    """Zero eligible elements contribute an empty sum but have no mean."""
    total = _finite(total)
    if count == 0:
        return None
    mean = total / count
    if total != 0 and mean == 0:
        raise FloatingPointError("Mean underflowed to zero")
    return mean


def _quality(voxels, squared_sum, centres, similarity_sum, span):
    mse = _mean(squared_sum, voxels)
    return Quality(
        voxels,
        squared_sum,
        mse,
        psnr(mse, span),
        centres,
        similarity_sum,
        _mean(similarity_sum, centres),
    )


def _summary(
    index,
    primary,
    secondary,
    *,
    boundary_n,
    boundary_sum,
    other_n,
    other_sum,
    pair_n,
    absolute_sum,
    signed_sum,
):
    return Summary(
        index,
        primary,
        secondary,
        boundary_n,
        boundary_sum,
        _mean(boundary_sum, boundary_n),
        other_n,
        other_sum,
        _mean(other_sum, other_n),
        pair_n,
        absolute_sum,
        signed_sum,
        _mean(absolute_sum, pair_n),
        _mean(signed_sum, pair_n),
    )


def _pool(slices: tuple[Summary, ...], span: float) -> Summary:
    """Recompute each measurement from pooled sufficient statistics."""

    def combine(regions):
        return _quality(
            sum(q.voxels for q in regions),
            math.fsum(q.squared_error_sum for q in regions),
            sum(q.centres for q in regions),
            math.fsum(q.ssim_sum for q in regions),
            span,
        )

    return _summary(
        None,
        combine([s.primary for s in slices]),
        combine([s.secondary for s in slices]),
        boundary_n=sum(s.boundary_voxels for s in slices),
        boundary_sum=math.fsum(s.boundary_absolute_sum for s in slices),
        other_n=sum(s.non_interface_voxels for s in slices),
        other_sum=math.fsum(s.non_interface_absolute_sum for s in slices),
        pair_n=sum(s.pairs for s in slices),
        absolute_sum=math.fsum(s.contrast_absolute_sum for s in slices),
        signed_sum=math.fsum(s.contrast_signed_sum for s in slices),
    )


def _similarities(reference, evaluated, combined, span, config: MetricConfig):
    """Calculate the full 2D map first, then select valid centres."""
    margin = config.perimeter
    if min(reference.shape) <= 2 * margin:
        return np.empty(0), np.empty(0)
    scalar, full = metrics.structural_similarity(
        reference, evaluated, data_range=span, **config.ssim_kwargs
    )
    if (
        full.shape != reference.shape
        or not np.isfinite(full).all()
        or not math.isfinite(scalar)
    ):
        raise FloatingPointError("Invalid SSIM output")
    valid = np.s_[margin:-margin, margin:-margin]
    centres = full[valid]
    return centres[combined[valid]], centres


def _snapshot(array):
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


def _anatomy(labels, regions, shape):
    """Validate masks and the complete set of ordered pairs once per reference."""
    if (
        not isinstance(labels, np.ndarray)
        or np.ma.isMaskedArray(labels)
        or labels.shape != shape
    ):
        raise ValueError("Expected unmasked tissue labels matching the reference shape")
    if regions is None:
        regions = build_regions(labels)
    if not isinstance(regions, Regions) or any(
        not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a)
        for a in (*regions.masks().values(), regions.pairs)
    ):
        raise TypeError("Expected Regions containing unmasked arrays")
    validate_regions(labels, regions)
    # Preserve order within each plane. Native archive pairs are grouped
    # by contact direction, so pairs for one slice need not be contiguous.
    pairs = regions.pairs
    order = np.argsort(pairs[:, 0, 0], kind="stable")
    ordered = pairs[order]
    ordered.setflags(write=False)
    splits = np.searchsorted(ordered[:, 0, 0], np.arange(1, shape[0]))
    by_slice = tuple(np.split(ordered[:, :, 1:], splits))
    return (
        _snapshot(regions.combined),
        _snapshot(regions.boundary),
        _snapshot(regions.non_interface),
        by_slice,
    )


class Evaluation:
    """Reuse validated anatomy, L and the reference across evaluated volumes.

    This numerical interface accepts no paths or affines. The caller must
    establish physical grid compatibility before passing any aligned arrays.
    """

    def __init__(
        self, reference: np.ndarray, labels: np.ndarray, regions: Regions | None = None
    ):
        self._span = reference_range(reference)
        self._config = load_metric_config()
        self._reference = _snapshot(reference)
        self._combined, self._boundary, self._other, self._pairs = _anatomy(
            labels, regions, reference.shape
        )

    @property
    def data_range(self) -> float:
        return self._span

    def measure(self, evaluated: np.ndarray) -> Measurements:
        """Validate D once and retain every plane, including those without pairs."""
        _image(evaluated)
        if evaluated.shape != self._reference.shape:
            raise ValueError("Evaluated shape must match the reference")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            slices = tuple(self._plane(k, plane) for k, plane in enumerate(evaluated))
        return Measurements(self._span, slices, _pool(slices, self._span))

    def _plane(self, k, evaluated):
        reference = self._reference[k]
        combined = self._combined[k]
        tissue, whole = _similarities(
            reference, evaluated, combined, self._span, self._config
        )
        absolute = np.abs(evaluated - reference)
        with np.errstate(under="raise"):
            squared = np.square(absolute)
        primary = _quality(
            int(combined.sum()),
            float(squared[combined].sum()),
            tissue.size,
            float(tissue.sum()),
            self._span,
        )
        secondary = _quality(
            squared.size,
            float(squared.sum()),
            whole.size,
            float(whole.sum()),
            self._span,
        )

        boundary = absolute[self._boundary[k]]
        other = absolute[self._other[k]]
        pairs = self._pairs[k]
        g, w = tuple(pairs[:, 0].T), tuple(pairs[:, 1].T)
        signed = (evaluated[w] - evaluated[g]) - (reference[w] - reference[g])
        return _summary(
            k,
            primary,
            secondary,
            boundary_n=boundary.size,
            boundary_sum=float(boundary.sum()),
            other_n=other.size,
            other_sum=float(other.sum()),
            pair_n=len(pairs),
            absolute_sum=float(np.abs(signed).sum()),
            signed_sum=math.fsum(signed),
        )

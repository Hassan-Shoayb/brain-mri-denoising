"""Paired, descriptive comparisons of protocol revision 2 measurement records."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real

from .metric_config import MetricConfig, load_metric_config

_ERRORS = ("boundary_contrast_error", "boundary_mae", "non_interface_mae")
_MEASURES = (
    "primary_psnr",
    "primary_ssim",
    "secondary_psnr",
    "secondary_ssim",
    *_ERRORS,
)
_STRENGTHS = (("G2", "G1"), ("M2", "M1"), ("N2", "N1"))


def _validate_value(value, psnr: bool) -> None:
    if value is None:
        return
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError("Expected a real measurement or None")
    if not isfinite(value) and not (psnr and value == inf):
        raise ValueError("Only PSNR can be positive infinity. Check nonfinite values")


@dataclass(frozen=True)
class Record:
    """One evaluation cell. None denotes NA. Keep signed bias in its original units."""

    evaluation_id: str
    noise_percent: int
    method: str
    primary_psnr: float | None = None
    primary_ssim: float | None = None
    secondary_psnr: float | None = None
    secondary_ssim: float | None = None
    boundary_contrast_error: float | None = None
    boundary_mae: float | None = None
    non_interface_mae: float | None = None
    signed_contrast_bias: float | None = None
    data_range: float | None = None  # Hand-set synthetic scores can omit L.

    def __post_init__(self):
        if self.data_range is not None:
            _validate_value(self.data_range, psnr=False)
            if self.data_range <= 0:
                raise ValueError("Expected a positive reference range")
        for name in (*_MEASURES, "signed_contrast_bias"):
            value = getattr(self, name)
            _validate_value(value, name.endswith("_psnr"))
            if name in _ERRORS and value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class Change:
    """An unrounded difference and its direction. Either field may be NA."""

    delta: float | None
    direction: str | None


def _change(a, b, config: MetricConfig) -> Change:
    if a is None or b is None:
        return Change(None, None)
    if a == b == inf:
        return Change(None, "tie")
    if a == inf or b == inf:
        return Change(inf, "increase") if a == inf else Change(-inf, "decrease")

    a, b = float(a), float(b)
    delta = a - b
    if not isfinite(delta):
        raise ValueError("Difference of finite measurements overflowed")
    if abs(delta) <= max(config.atol, config.rtol * max(abs(a), abs(b))):
        return Change(delta, "tie")
    return Change(delta, "increase" if delta > 0 else "decrease")


def compare_values(
    filtered: float | None, control: float | None, *, psnr: bool = False
) -> Change:
    """Apply the symmetric numerical tie rule before any display rounding."""
    _validate_value(filtered, psnr)
    _validate_value(control, psnr)
    return _change(filtered, control, load_metric_config())


def _quality_key(region: str, score: str) -> str:
    if region not in ("primary", "secondary") or score not in ("psnr", "ssim"):
        raise ValueError("Expected primary or secondary and psnr or ssim")
    return f"{region}_{score}"


@dataclass(frozen=True)
class Comparison:
    """Keep both source records and every paired change, including ties and NA."""

    evaluated: Record
    baseline: Record
    changes: dict[str, Change]

    def trade_off(self, region: str, score: str) -> bool | None:
        """A potential trade-off needs increases in both quality and contrast error."""
        quality = self.changes[_quality_key(region, score)].direction
        error = self.changes["boundary_contrast_error"].direction
        if quality is None or error is None:
            return None
        return quality == error == "increase"


def _index(records: Iterable[Record], config: MetricConfig) -> dict[str, Record]:
    """Require one record per supplied cell and verify its ID against the matrix."""
    cells = {}
    for record in records:
        if (
            not isinstance(record, Record)
            or type(record.noise_percent) is not int
            or not isinstance(record.method, str)
            or not isinstance(record.evaluation_id, str)
            or config.matrix.get(record.noise_percent, {}).get(record.method)
            != record.evaluation_id
        ):
            raise ValueError("Evaluation ID, noise and method must match the matrix")
        if record.evaluation_id in cells:
            raise ValueError(f"Duplicate evaluation ID {record.evaluation_id}")
        cells[record.evaluation_id] = record
    if len({r.data_range for r in cells.values()}) > 1:
        raise ValueError("All records must use the same reference range")
    return cells


def _pair(evaluated: Record, baseline: Record, config: MetricConfig) -> Comparison:
    changes = {
        key: _change(getattr(evaluated, key), getattr(baseline, key), config)
        for key in _MEASURES
    }
    return Comparison(evaluated, baseline, changes)


def compare_controls(records: Iterable[Record]) -> tuple[Comparison, ...]:
    """Pair each supplied filtered cell with U at the same noise, in matrix order."""
    config = load_metric_config()
    cells = _index(records, config)
    comparisons = []
    for row in config.matrix.values():
        for method, key in row.items():
            if method == "U" or key not in cells:
                continue
            if row["U"] not in cells:
                raise ValueError(f"Missing same-noise control for {key}")
            comparisons.append(_pair(cells[key], cells[row["U"]], config))
    return tuple(comparisons)


def compare_strengths(records: Iterable[Record]) -> tuple[Comparison, ...]:
    """RQ3 compares the larger setting minus the smaller within method and noise."""
    config = load_metric_config()
    cells = _index(records, config)
    comparisons = []
    for row in config.matrix.values():
        for high, low in _STRENGTHS:
            if row[high] not in cells and row[low] not in cells:
                continue
            if row[high] not in cells or row[low] not in cells:
                raise ValueError(f"Expected both {row[high]} and {row[low]}")
            comparisons.append(_pair(cells[row[high]], cells[row[low]], config))
    return tuple(comparisons)


@dataclass(frozen=True)
class Discordance:
    numerator: int
    denominator: int
    proportion: float | None


def discordance(
    comparisons: Iterable[Comparison], region: str, score: str
) -> Discordance:
    """Summarise one RQ2 score and region, counting each filtered cell once."""
    key = _quality_key(region, score)
    config = load_metric_config()
    numerator = denominator = 0
    seen = set()
    controls = {}
    for pair in comparisons:
        cell, control = pair.evaluated, pair.baseline
        if (
            control.method != "U"
            or cell.method == "U"
            or cell.noise_percent != control.noise_percent
        ):
            raise ValueError("Discordance requires same-noise control comparisons")
        _index((cell, control), config)
        if pair != _pair(cell, control, config):
            raise ValueError(
                "Inconsistent changes for the supplied measurement records"
            )
        if cell.evaluation_id in seen:
            raise ValueError(f"Duplicate comparison for {cell.evaluation_id}")
        seen.add(cell.evaluation_id)
        if controls.setdefault(cell.noise_percent, control) != control:
            raise ValueError("Ambiguous controls at the same noise level")

        error = pair.changes["boundary_contrast_error"].direction
        if pair.changes[key].direction == "increase" and error is not None:
            denominator += 1
            numerator += error == "increase"
    if len({r.data_range for r in controls.values()}) > 1:
        raise ValueError("All controls must use the same reference range")
    return Discordance(
        numerator, denominator, numerator / denominator if denominator else None
    )

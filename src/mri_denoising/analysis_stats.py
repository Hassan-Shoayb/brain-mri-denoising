"""Reconstruct revision 2 comparisons independently from pooled cell values."""

import math
from itertools import product

from .comparisons import Record
from .metric_config import load_metric_config

SCORES = ("primary_psnr", "primary_ssim", "secondary_psnr", "secondary_ssim")
CONTRAST = "boundary_contrast_error"
ERRORS = ("boundary_mae", "non_interface_mae", CONTRAST)
BIAS = "signed_contrast_bias"
METRICS = (*SCORES, *ERRORS, BIAS)
_DIRECTIONS = ("increase", "decrease", "tie", None)


def _index(cells, matrix):
    indexed = {}
    required = {"evaluation_id", "noise", "code", "median_seconds", *METRICS}
    for cell in cells:
        if not required.issubset(cell):
            raise ValueError("Missing analysis fields")
        key, n, code = cell["evaluation_id"], cell["noise"], cell["code"]
        if (
            type(n) is not int
            or not isinstance(key, str)
            or not isinstance(code, str)
            or matrix.get(n, {}).get(code) != key
            or key in indexed
        ):
            raise ValueError(f"Invalid or duplicate design cell {key}")
        # Reuse the project's input constraints, independent of its paired analysis.
        Record(key, n, code, **{name: cell[name] for name in METRICS})
        seconds = cell["median_seconds"]
        if code == "U":
            if seconds is not None:
                raise ValueError("Unfiltered runtime must be NA")
        elif (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError(f"Invalid median runtime for {key}")
        indexed[key] = cell
    if len(indexed) != 35:
        raise ValueError("Expected the complete 35-cell matrix")
    return indexed


def _tied(a, b, config):
    # math.isclose is symmetric and treats equal positive infinities as equal.
    return math.isclose(a, b, abs_tol=config.atol, rel_tol=config.rtol)


def _change(a, b, config):
    if a is None or b is None:
        return None, None
    if a == b == math.inf:
        return None, "tie"
    delta = float(a) - float(b)
    if not math.isfinite(delta) and math.isfinite(a) and math.isfinite(b):
        raise ValueError("Paired difference overflow")
    if _tied(a, b, config):
        return delta, "tie"
    return delta, "increase" if a > b else "decrease"


def _pair(cell, baseline, config):
    """Keep native-unit deltas and relative changes in the three errors."""
    result = {
        "evaluated": cell["evaluation_id"],
        "baseline": baseline["evaluation_id"],
        "noise": cell["noise"],
        "code": cell["code"],
    }
    for metric in METRICS:
        base = baseline[metric]
        delta, direction = _change(cell[metric], base, config)
        result[f"{metric}_delta"] = delta
        result[f"{metric}_direction"] = direction
        if metric in ERRORS:
            pct = None if delta is None or base == 0 else 100 * delta / base
            if pct is not None and not math.isfinite(pct):
                raise ValueError("Relative error change overflow")
            result[f"{metric}_percent"] = pct
    if baseline["code"] != "U":
        x = result["non_interface_mae_direction"]
        y = result[f"{CONTRAST}_direction"]
        result["trade_off"] = (
            None if None in (x, y) else (x, y) == ("decrease", "increase")
        )
    return result


def _extremes(group, metric, config):
    """Tie against the actual extrema. Missing values have no rank."""
    values = {c["evaluation_id"]: c[metric] for c in group if c[metric] is not None}

    def extreme(select):
        value = select(values.values(), default=None)
        return value, [k for k, v in values.items() if _tied(v, value, config)]

    low, high = extreme(min), extreme(max)
    if metric == BIAS:
        return dict(
            minimum_value=low[0],
            minimum_ids=low[1],
            maximum_value=high[0],
            maximum_ids=high[1],
        )
    higher = metric in SCORES
    best, worst = (high, low) if higher else (low, high)
    return dict(
        metric=metric,
        preferred="higher" if higher else "lower",
        best_value=best[0],
        best_ids=best[1],
        worst_value=worst[0],
        worst_ids=worst[1],
    )


def _classify(controls, score):
    """Partition all cells before restricting the denominator to eligible gains."""
    groups = {key: [] for key in product(_DIRECTIONS, repeat=2)}
    quality_ids = {key: [] for key in _DIRECTIONS}
    eligible, missing = [], []
    for row in controls:
        key = row["evaluated"]
        quality = row[f"{score}_direction"]
        error = row[f"{CONTRAST}_direction"]
        groups[quality, error].append(key)
        quality_ids[quality].append(key)
        if None in (quality, error):
            missing.append(key)
        elif quality == "increase":
            eligible.append(key)
    quadrants = [
        dict(
            score=score, quality_direction=q, error_direction=e, count=len(ids), ids=ids
        )
        for (q, e), ids in groups.items()
    ]
    up, down, ties = (groups["increase", d] for d in _DIRECTIONS[:3])
    proportion = len(up) / len(eligible) if eligible else None
    return dict(
        score=score,
        total_filtered=len(controls),
        quality_improvements=len(quality_ids["increase"]),
        quality_improvement_ids=quality_ids["increase"],
        quality_ties=len(quality_ids["tie"]),
        quality_tie_ids=quality_ids["tie"],
        quality_declines=len(quality_ids["decrease"]),
        quality_decline_ids=quality_ids["decrease"],
        quality_missing=len(quality_ids[None]),
        quality_missing_ids=quality_ids[None],
        missing_comparisons=len(missing),
        missing_ids=missing,
        boundary_improvements=len(down),
        boundary_improvement_ids=down,
        boundary_ties=len(ties),
        boundary_tie_ids=ties,
        boundary_deteriorations=len(up),
        discordant_ids=up,
        eligible_ids=eligible,
        numerator=len(up),
        denominator=len(eligible),
        proportion=proportion,
        percentage=None if proportion is None else 100 * proportion,
    ), quadrants


def analyse(cells: list[dict]) -> dict[str, list[dict]]:
    """Analyse the projected 35-cell matrix in canonical order without changing it."""
    config = load_metric_config()
    indexed = _index(cells, config.matrix)
    controls, strengths, rankings, bias = [], [], [], []
    for noise, row in config.matrix.items():
        group = [indexed[key] for key in row.values()]
        for metric in (*SCORES, *ERRORS, "median_seconds"):
            rankings.append({"noise": noise, **_extremes(group, metric, config)})
        bias.append({"noise": noise, **_extremes(group, BIAS, config)})
        for code, key in row.items():
            if code == "U":
                continue
            controls.append(_pair(indexed[key], indexed[row["U"]], config))
            if code.endswith("2"):
                low = row[code[0] + "1"]
                strengths.append(_pair(indexed[key], indexed[low], config))
    discordance, quadrants = [], []
    for score in SCORES:
        summary, groups = _classify(controls, score)
        discordance.append(summary)
        quadrants.extend(groups)
    return dict(
        controls=controls,
        strengths=strengths,
        rankings=rankings,
        bias=bias,
        discordance=discordance,
        quadrants=quadrants,
    )


def _token(value):
    if value is None:
        return "NA"
    if value in (math.inf, -math.inf):
        return "+inf" if value > 0 else "-inf"
    return value


def verify_stored(tables: dict, comparisons: dict, discordance: dict) -> None:
    """Require exact agreement with the original JSON, including all paired IDs."""
    for name, count in (("controls", 30), ("strengths", 15)):
        rows = tables[name]
        if len(rows) != count or len(comparisons[name]) != count:
            raise ValueError(f"Incomplete {name} comparisons")
        for row, saved in zip(rows, comparisons[name], strict=True):
            # Revision 2 preserved signed bias in each cell, outside paired changes.
            expected = {
                metric: {
                    k: _token(row[f"{metric}_{k}"]) for k in ("delta", "direction")
                }
                for metric in (*SCORES, *ERRORS)
            }
            if (
                saved["evaluated"] != row["evaluated"]
                or saved["baseline"] != row["baseline"]
                or saved["changes"] != expected
            ):
                raise ValueError(f"Stored {name} differ for {row['evaluated']}")
    if [row["score"] for row in tables["discordance"]] != list(SCORES):
        raise ValueError("Expected all four discordance summaries")
    for row in tables["discordance"]:
        score = row["score"]
        saved = discordance[score].copy()
        saved["missing_ids"] = list(saved.pop("missing_reasons"))
        expected = {k: _token(v) for k, v in row.items() if k != "score"}
        if saved != expected:
            raise ValueError(f"Stored discordance differs for {score}")

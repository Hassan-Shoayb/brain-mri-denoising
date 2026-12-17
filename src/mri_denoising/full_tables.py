"""Descriptive revision 2 tables for a complete, verified 35-cell run."""

import csv
import math
import re
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .comparisons import compare_controls, compare_strengths, discordance
from .metric_config import load_metric_config
from .metrics import Measurements
from .pilot_outputs import _table


def _validate(results, timings):
    matrix = load_metric_config().matrix
    cells = [key for row in matrix.values() for key in row.values()]
    if list(results) != cells or set(timings) != set(cells):
        raise ValueError(
            "Missing, duplicate, unknown or out-of-order experimental cells"
        )
    positions = []
    for key, result in results.items():
        if result.volume.index is not None or [s.index for s in result.slices] != list(
            range(181)
        ):
            raise ValueError(f"Missing, duplicate or out-of-order slices for {key}")
        t = timings[key]
        if key.endswith("-U"):
            if t is not None:
                raise ValueError(f"Control runtime must be NA for {key}")
            continue
        if not isinstance(t, dict):
            raise ValueError(f"Missing timing for {key}")
        ticks = t.get("elapsed_ns")
        seconds = t.get("elapsed_seconds")
        hashes = t.get("output_sha256")
        if (
            type(t.get("position")) is not int
            or not isinstance(ticks, list)
            or len(ticks) != 3
            or any(type(n) is not int or n <= 0 for n in ticks)
            or not isinstance(seconds, list)
            or any(type(x) not in (float, int) for x in seconds)
            or seconds != [n / 1_000_000_000 for n in ticks]
            or t.get("median_seconds") != median(seconds)
            or not isinstance(hashes, list)
            or len(hashes) != 4
            or any(h != hashes[0] for h in hashes)
            or not isinstance(hashes[0], str)
            or not re.fullmatch(r"[a-f0-9]{64}", hashes[0])
        ):
            raise ValueError(f"Invalid benchmark record for {key}")
        positions.append(t["position"])
    if sorted(positions) != list(range(1, 31)):
        raise ValueError("Missing or duplicate benchmark positions")


def _breakdown(controls, region, score):
    """Expand the approved proportion into an auditable partition of the IDs."""
    summary = discordance(controls, region, score)
    metric = f"{region}_{score}"
    error = "boundary_contrast_error"
    quality = {"increase": [], "tie": [], "decrease": [], None: []}
    boundary = {"decrease": [], "tie": [], "increase": []}
    eligible = []
    missing = {}
    for pair in controls:
        key = pair.evaluated.evaluation_id
        q = pair.changes[metric].direction
        b = pair.changes[error].direction
        quality[q].append(key)
        if q is None or b is None:
            missing[key] = [
                f"{r.evaluation_id} has undefined {name}"
                for r in (pair.evaluated, pair.baseline)
                for name in (metric, error)
                if getattr(r, name) is None
            ]
        if q == "increase" and b is not None:
            eligible.append(key)
            boundary[b].append(key)
    if (
        sum(map(len, boundary.values())) != summary.denominator
        or len(eligible) != summary.denominator
        or len(boundary["increase"]) != summary.numerator
    ):
        raise ValueError(f"Inconsistent discordance counts for {metric}")
    return {
        "total_filtered": len(controls),
        "quality_improvements": len(quality["increase"]),
        "quality_ties": len(quality["tie"]),
        "quality_declines": len(quality["decrease"]),
        "quality_missing": len(quality[None]),
        "missing_comparisons": len(missing),
        "boundary_improvements": len(boundary["decrease"]),
        "boundary_ties": len(boundary["tie"]),
        "boundary_deteriorations": len(boundary["increase"]),
        **asdict(summary),
        "percentage": None if summary.proportion is None else 100 * summary.proportion,
        "eligible_ids": eligible,
        "discordant_ids": boundary["increase"],
        "boundary_improvement_ids": boundary["decrease"],
        "boundary_tie_ids": boundary["tie"],
        "quality_improvement_ids": quality["increase"],
        "quality_tie_ids": quality["tie"],
        "quality_decline_ids": quality["decrease"],
        "quality_missing_ids": quality[None],
        "missing_reasons": missing,
    }


def _text(value, *, display=False):
    if value is None:
        return "NA"
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("Unexpected NaN in experimental table")
        if math.isinf(value):
            return "+inf" if value > 0 else "-inf"
        return f"{value:.8g}" if display else repr(float(value))
    return str(value)


def _csv(path, rows):
    """Preserve binary64 precision and distinguish NA, +inf and -inf on reload."""
    fields = list(rows[0])
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([_text(row[k]) for k in fields])
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        if next(reader) != fields:
            raise ValueError(f"Changed header in {path.name}")
        for saved, row in zip(reader, rows, strict=True):
            for token, field in zip(saved, fields, strict=True):
                original = row[field]
                if token != _text(original) or (
                    isinstance(original, float) and float(token) != original
                ):
                    raise ValueError(f"Changed value in {path.name}, {field}")


def _measurements(key, span, summary):
    """Keep denominators and sufficient statistics alongside every value."""
    fields = asdict(summary)
    flat = {"evaluation_id": key, "data_range": span}
    for region in ("primary", "secondary"):
        for name, value in fields.pop(region).items():
            flat[f"{region}_{name}"] = value
    return flat | fields


def _comparison(pair):
    return {
        "evaluated": pair.evaluated.evaluation_id,
        "baseline": pair.baseline.evaluation_id,
        "changes": {name: asdict(change) for name, change in pair.changes.items()},
    }


def _differences(pair):
    fields = {"evaluated": pair["evaluated"], "baseline": pair["baseline"]}
    for name, change in pair["changes"].items():
        fields[f"{name}_delta"] = change["delta"]
        fields[f"{name}_direction"] = change["direction"]
    return fields


def _discordance_row(metric, result):
    row = {"quality_score": metric}
    for name, value in result.items():
        if isinstance(value, list):
            value = " ".join(value)
        if isinstance(value, dict):
            value = " / ".join(f"{k} ({', '.join(v)})" for k, v in value.items())
        row[name] = value
    return row


def _markdown(run_id, volumes, times, comparisons, breakdowns):
    def show(value):
        return _text(value, display=True)

    def grid(rows, columns):
        entries = [[show(row[k]) for k in columns] for row in rows]
        return _table(columns.values(), entries)

    blocks = [
        "# BrainWeb full-volume measurements",
        f"Run `{run_id}` · Revision 2 · One simulated anatomy",
        "Tissue covers GM and WM. Whole covers the entire volume. PSNR is in dB. "
        "SSIM is unitless. MSE uses squared native units. Absolute errors and "
        "signed bias use native units. Scores are shown to eight significant "
        "digits. CSV and JSON retain full precision. NA means undefined or "
        "inapplicable.",
        "## Reconstruction",
        grid(
            volumes,
            {
                "evaluation_id": "Cell",
                "primary_mse": "Tissue MSE",
                "primary_psnr": "Tissue PSNR",
                "primary_ssim": "Tissue SSIM",
                "secondary_mse": "Whole MSE",
                "secondary_psnr": "Whole PSNR",
                "secondary_ssim": "Whole SSIM",
            },
        ),
        "## Anatomy",
        "Boundary and non-interface MAE count each voxel once. "
        "Contrast error and signed bias count each GM–WM contact once.",
        grid(
            volumes,
            {
                "evaluation_id": "Cell",
                "boundary_mae": "Boundary MAE",
                "non_interface_mae": "Non-interface MAE",
                "boundary_contrast_error": "Contrast error",
                "signed_contrast_bias": "Signed contrast bias",
            },
        ),
        "## CPU filtering time in execution order",
        "Times are full-volume wall-clock seconds after one untimed warm-up. "
        "All controls have NA runtime. The first timed output supplies the "
        "measurements after all four fingerprints agree.",
        _table(
            ["Order", "Cell", "Run 1 (s)", "Run 2 (s)", "Run 3 (s)", "Median (s)"],
            [
                [
                    t["position"],
                    t["evaluation_id"],
                    *(f"{t[f'repeat_{i}_s']:.9f}" for i in range(1, 4)),
                    f"{t['median_seconds']:.9f}",
                ]
                for t in times
            ],
        ),
        "## Paired changes",
        "Arrows show numerical direction before rounding (↑ increase, ↓ decrease, "
        "= numerical tie). Lower absolute errors mean closer agreement with "
        "the reference. Higher PSNR and SSIM mean higher reconstruction scores.",
    ]
    headings = {
        "primary_psnr": "Tissue PSNR",
        "primary_ssim": "Tissue SSIM",
        "secondary_psnr": "Whole PSNR",
        "secondary_ssim": "Whole SSIM",
        "boundary_mae": "Boundary MAE",
        "non_interface_mae": "Non-interface MAE",
        "boundary_contrast_error": "Contrast error",
    }
    arrows = {"increase": "↑", "decrease": "↓", "tie": "=", None: ""}
    for heading, pairs in comparisons.items():
        rows = []
        for pair in pairs:
            row = [f"{pair['evaluated']} − {pair['baseline']}"]
            for name in headings:
                change = pair["changes"][name]
                row.append(
                    f"{show(change['delta'])} {arrows[change['direction']]}".strip()
                )
            rows.append(row)
        blocks.extend(
            [f"### {heading}", _table(["Difference", *headings.values()], rows)]
        )
    displayed = [
        row | {"quality_score": headings[row["quality_score"]]} for row in breakdowns
    ]
    blocks.extend(
        [
            "## Descriptive discordance",
            "Only score increases with a defined contrast error comparison qualify. "
            "Boundary counts use those cells and compare each with its same-noise "
            "control. Missing comparisons include either missing score or error.",
            grid(
                displayed,
                {
                    "quality_score": "Score",
                    "total_filtered": "Filtered",
                    "quality_improvements": "Score ↑",
                    "quality_ties": "Score =",
                    "quality_declines": "Score ↓",
                    "quality_missing": "Score NA",
                    "missing_comparisons": "Missing comparisons",
                },
            ),
            grid(
                displayed,
                {
                    "quality_score": "Score",
                    "boundary_improvements": "Error ↓",
                    "boundary_ties": "Error =",
                    "boundary_deteriorations": "Error ↑",
                    "numerator": "Numerator",
                    "denominator": "Denominator",
                    "proportion": "Proportion",
                    "percentage": "Percent",
                },
            ),
        ]
    )
    for row in breakdowns:
        blocks.append(f"### {headings[row['quality_score']]}")
        for title, field in [
            ("Eligible cells", "eligible_ids"),
            ("Lower contrast error", "boundary_improvement_ids"),
            ("Tied contrast error", "boundary_tie_ids"),
            ("Higher contrast error (discordant)", "discordant_ids"),
            ("Quality ties", "quality_tie_ids"),
            ("Missing comparisons", "missing_reasons"),
        ]:
            blocks.append(f"{title} — {row[field] or 'None'}")
    return "\n\n".join(blocks) + "\n"


def summarise(
    folder: Path, results: dict[str, Measurements], timings: dict[str, dict | None]
) -> dict:
    """Write local tables only after verifying all cells, planes and timings."""
    _validate(results, timings)
    records = [r.to_record(key) for key, r in results.items()]
    controls = compare_controls(records)
    strengths = compare_strengths(records)
    if len(controls) != 30 or len(strengths) != 15:
        raise ValueError("Incomplete paired experimental comparisons")
    discordant = {
        f"{region}_{score}": _breakdown(controls, region, score)
        for region in ("primary", "secondary")
        for score in ("psnr", "ssim")
    }
    control_rows = [_comparison(p) for p in controls]
    strength_rows = [_comparison(p) for p in strengths]
    breakdowns = [_discordance_row(k, v) for k, v in discordant.items()]
    volumes, times, slices = [], [], []
    for key, result in results.items():
        t = timings[key]
        volume = _measurements(key, result.data_range, result.volume)
        del volume["index"]
        volume["median_seconds"] = t["median_seconds"] if t else None
        volumes.append(volume)
        slices.extend(_measurements(key, result.data_range, s) for s in result.slices)
        if t:
            row = {"position": t["position"], "evaluation_id": key}
            for i, ns in enumerate(t["elapsed_ns"], 1):
                row[f"repeat_{i}_ns"] = ns
                row[f"repeat_{i}_s"] = t["elapsed_seconds"][i - 1]
            times.append(row | {"median_seconds": t["median_seconds"]})
    times.sort(key=lambda r: r["position"])
    _csv(folder / "volumes.csv", volumes)
    _csv(folder / "slices.csv", slices)
    _csv(folder / "timings.csv", times)
    _csv(folder / "controls.csv", [_differences(p) for p in control_rows])
    _csv(folder / "strengths.csv", [_differences(p) for p in strength_rows])
    _csv(folder / "discordance.csv", breakdowns)
    comparisons = {
        "Filtered minus same-noise control": control_rows,
        "Larger minus smaller parameter within each family": strength_rows,
    }
    with (folder / "tables.md").open("x", encoding="utf-8") as stream:
        stream.write(_markdown(folder.name, volumes, times, comparisons, breakdowns))
    return {
        "controls": control_rows,
        "strengths": strength_rows,
        "discordance": discordant,
        "totals": {
            "volume_records": len(volumes),
            "slice_records": len(slices),
            "control_comparisons": len(controls),
            "strength_comparisons": len(strengths),
            "warmups": len(times),
            "timed_repetitions": 3 * len(times),
            "filtered_passes": 4 * len(times),
        },
    }

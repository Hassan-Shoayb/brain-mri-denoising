"""Exclusive local writes, round-trip checks and descriptive pilot tables."""

import json
from dataclasses import asdict
from pathlib import Path

from .brainweb import sha256
from .comparisons import compare_controls, compare_strengths
from .metrics import Measurements, results_json
from .pilot import CELLS, LABEL


def write_json(path: Path, *, label=LABEL, **values):
    """Use revision 2 NA and infinity tokens. Reject overwriting or lossy reloads."""
    text = results_json({"label": label, **values})
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if json.dumps(saved, allow_nan=False) != text:
        raise ValueError(f"JSON round trip failed for {path.name}")
    return saved


def _decode(value):
    if isinstance(value, dict):
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return tuple(_decode(v) for v in value)
    return {"NA": None, "+inf": float("inf"), "-inf": float("-inf")}.get(value, value)


def save_cell(folder, key, result: Measurements, checks):
    if key not in CELLS:
        raise ValueError("Unapproved pilot cell")
    saved = write_json(
        folder / f"{key}.json",
        evaluation_id=key,
        measurements=result,
        verification=checks,
    )
    if _decode(saved["measurements"]) != asdict(result):
        raise ValueError(f"Loss of measurement precision or missing values in {key}")


def _comparison(pair):
    return {
        "evaluated": pair.evaluated.evaluation_id,
        "baseline": pair.baseline.evaluation_id,
        "changes": pair.changes,
    }


def _table(headings, rows):
    def line(values):
        return "| " + " | ".join(str(x) for x in values) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *map(line, rows)])


def _display(value):
    return "NA" if value is None else f"{value:.8g}"


def _tables(results, controls, strengths):
    rows = []
    for key, result in results.items():
        s = result.volume
        values = (
            s.primary.mse,
            s.primary.psnr,
            s.primary.ssim,
            s.boundary_mae,
            s.non_interface_mae,
            s.boundary_contrast_error,
            s.signed_contrast_bias,
            s.secondary.mse,
            s.secondary.psnr,
            s.secondary.ssim,
        )
        rows.append([key, *map(_display, values)])
    headings = [
        "Cell",
        "Tissue MSE",
        "Tissue PSNR",
        "Tissue SSIM",
        "Boundary MAE",
        "Non-interface MAE",
        "Contrast error",
        "Signed bias",
        "Whole MSE",
        "Whole PSNR",
        "Whole SSIM",
    ]
    blocks = [
        f"# {LABEL}",
        "## Volume measurements",
        "PSNR in dB. SSIM is unitless. Errors and bias use native intensity "
        "units, squared for MSE. See JSON for full precision.",
        _table(headings, rows),
    ]
    for name, pairs in (
        ("Same-noise controls", controls),
        ("Within method", strengths),
    ):
        rows = []
        keys = tuple(pairs[0].changes)
        for pair in pairs:
            row = [f"{pair.evaluated.evaluation_id} − {pair.baseline.evaluation_id}"]
            for key in keys:
                change = pair.changes[key]
                row.append(f"{_display(change.delta)} ({change.direction or 'NA'})")
            rows.append(row)
        blocks.extend([f"## {name}", _table(["Difference", *keys], rows)])
    return "\n\n".join(blocks) + "\n"


def summarise(folder: Path, results: dict[str, Measurements]) -> dict:
    """Reject incomplete results before comparing any records."""
    if tuple(results) != CELLS:
        raise ValueError("Missing, extra or out-of-order pilot cells")
    expected = tuple(range(181))
    for key, result in results.items():
        if tuple(s.index for s in result.slices) != expected:
            raise ValueError(f"Missing, duplicate or out-of-order slices in {key}")
        saved = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
        if saved["evaluation_id"] != key or _decode(saved["measurements"]) != asdict(
            result
        ):
            raise ValueError(f"Saved measurement mismatch for {key}")
    records = [r.to_record(key) for key, r in results.items()]
    controls = compare_controls(records)
    strengths = compare_strengths(records)
    if len(controls) != 6 or len(strengths) != 3:
        raise ValueError("Incomplete comparisons")
    write_json(
        folder / "comparisons.json",
        controls=list(map(_comparison, controls)),
        strengths=list(map(_comparison, strengths)),
    )
    with (folder / "tables.md").open("x", encoding="utf-8") as stream:
        stream.write(_tables(results, controls, strengths))
    return {
        "volume_records": len(results),
        "slice_records": sum(len(r.slices) for r in results.values()),
        "control_comparisons": len(controls),
        "strength_comparisons": len(strengths),
    }


def seal(folder: Path, *, label=LABEL):
    """Cover all artifacts except the checksum inventory itself."""

    def inventory():
        return {
            p.relative_to(folder).as_posix(): sha256(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "checksums.json"
        }

    saved = write_json(folder / "checksums.json", label=label, sha256=inventory())
    if saved["sha256"] != inventory():
        raise ValueError("Saved pilot output checksums disagree")

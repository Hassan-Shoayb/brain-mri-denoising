"""Read the accepted Milestone 6 records and produce a new local analysis."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

from .analysis_stats import BIAS, ERRORS, METRICS, SCORES, analyse, verify_stored
from .brainweb import sha256
from .config import PROJECT_ROOT
from .full_tables import _csv
from .metric_config import load_metric_config
from .pilot_outputs import seal, write_json

RUN = "full-20261217T175756Z-422eca98"
SOURCE = PROJECT_ROOT / "results/full_experiment" / RUN
OUTPUT = PROJECT_ROOT / "results/analysis"
INVENTORY = "56550fc374d401c850dc12563986343ebdfbfeb85bd5bc97bd9f758c0583b697"
EXECUTION = "b4dcb374a7f9fbd66736730966974c6f052d5bb6"
LABEL = "Milestone 7 | Descriptive analysis of one BrainWeb phantom"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_source(folder: Path) -> dict:
    """Verify the inventory and snapshot all files, including Finder metadata."""
    path = folder / "checksums.json"
    if folder.resolve() != folder or path.is_symlink() or sha256(path) != INVENTORY:
        raise ValueError("Wrong source directory or inventory")
    expected = _read(path)["sha256"]
    if len(expected) != 86:
        raise ValueError("Incomplete inventory")
    snapshot = {}
    for entry in sorted(folder.rglob("*")):
        if entry.is_symlink():
            raise ValueError("Unexpected link inside the experiment")
        if entry.is_file():
            name = entry.relative_to(folder).as_posix()
            if (
                name not in expected
                and name != "checksums.json"
                and entry.name != ".DS_Store"
            ):
                raise ValueError(f"Unexpected source file {name}")
            digest = sha256(entry)
            if name in expected and digest != expected[name]:
                raise ValueError(f"Changed source {name}")
            snapshot[name] = (digest, entry.stat().st_mtime_ns)
    if not expected.keys() <= snapshot.keys():
        raise ValueError("Missing experimental file")
    return snapshot


def _timing(key, record):
    """Check nanosecond-to-second conversion and recompute the stored median."""
    ticks = record["elapsed_ns"]
    if len(ticks) != 3 or any(type(x) is not int or x <= 0 for x in ticks):
        raise ValueError(f"Invalid durations for {key}")
    times = [x / 1_000_000_000 for x in ticks]
    if times != record["elapsed_seconds"] or median(times) != record["median_seconds"]:
        raise ValueError(f"Inconsistent durations or median for {key}")
    for sample in ("before", "after"):
        conditions = record[sample]
        if (
            "Battery Power" not in conditions["power"]
            or conditions["power_mode"].get("lowpowermode") != "1"
        ):
            raise ValueError("Review recorded power conditions before reporting")
    return {
        "evaluation_id": key,
        "position": record["position"],
        **{f"repeat_{i}_s": x for i, x in enumerate(times, 1)},
        "median_seconds": median(times),
        "range_seconds": max(times) - min(times),
    }


def _cells(folder):
    """Read only the stored pooled measurements and original timing records."""
    manifest = _read(folder / "manifest.json")
    matrix = load_metric_config(folder / "experiment.yaml").matrix
    ids = [key for row in matrix.values() for key in row.values()]
    if (
        manifest["run_id"] != RUN
        or manifest["commit"] != EXECUTION
        or manifest["status"] != "technical checks passed"
        or manifest["cells"] != [f"cells/{k}.json" for k in ids]
        or sha256(PROJECT_ROOT / "configs/experiment.yaml")
        != sha256(folder / "experiment.yaml")
        or sha256(PROJECT_ROOT / "uv.lock") != manifest["sha256"]["uv.lock"]
    ):
        raise ValueError("Run identity, protocol or lock mismatch")
    cells, timings = [], []
    for n, methods in matrix.items():
        for code, key in methods.items():
            cell = _read(folder / f"cells/{key}.json")
            data = cell["measurements"]
            if (
                cell["evaluation_id"] != key
                or cell["noise_percent"] != n
                or data["data_range"] != manifest["data_range"]
            ):
                raise ValueError(f"Wrong condition or reference range for {key}")
            seconds = None
            if code != "U":
                timing = _timing(key, cell["timing"])
                timings.append(timing)
                seconds = timing["median_seconds"]
            elif cell["timing"] != "NA":
                raise ValueError("Control must have NA runtime")
            v = data["volume"]
            values = {
                metric: v[region][score]
                for metric in SCORES
                for region, score in [metric.split("_")]
            }
            cells.append(
                dict(
                    evaluation_id=key,
                    noise=n,
                    code=code,
                    **values,
                    **{field: v[field] for field in (*ERRORS, BIAS)},
                    median_seconds=seconds,
                )
            )
    timings.sort(key=lambda t: t["position"])
    if [t["position"] for t in timings] != list(range(1, 31)) or [
        t["evaluation_id"] for t in timings
    ] != _read(folder / "order.json")["shuffled"]:
        raise ValueError("Incorrect repetition coverage or order")
    return cells, timings


def effect_sizes(cells, controls, discordance):
    """One row per measurement for each distinct discordant cell, without pooling."""
    by_id = {r["evaluation_id"]: r for r in cells}
    rows = []
    for pair in controls:
        key, base = pair["evaluated"], pair["baseline"]
        scores = [d["score"] for d in discordance if key in d["discordant_ids"]]
        if not scores:
            continue
        for field in METRICS:
            delta = pair[f"{field}_delta"]
            rows.append(
                dict(
                    evaluated=key,
                    baseline=base,
                    metric=field,
                    control=by_id[base][field],
                    filtered=by_id[key][field],
                    delta=delta,
                    absolute_delta=None if delta is None else abs(delta),
                    relative_error_percent=pair.get(f"{field}_percent"),
                    discordant_for_score=field in scores,
                )
            )
    return rows


def _validate_extremes(cells, rankings):
    """Check both ends of the ranking by independently sorting eligible records."""
    for row in rankings:
        metric = row["metric"]
        ordered = sorted(
            c[metric]
            for c in cells
            if c["noise"] == row["noise"] and c[metric] is not None
        )
        if metric in SCORES:
            ordered.reverse()
        if (ordered[0], ordered[-1]) != (row["best_value"], row["worst_value"]):
            raise ValueError(f"Inconsistent extremes for {metric}")


def reconstruct(folder):
    cells, timings = _cells(folder)
    tables = analyse(cells)
    verify_stored(
        tables, _read(folder / "comparisons.json"), _read(folder / "discordance.json")
    )
    _validate_extremes(cells, tables["rankings"])
    if analyse(list(reversed(cells))) != tables:
        raise ValueError("Results changed with input order")
    effects = effect_sizes(cells, tables["controls"], tables["discordance"])
    return dict(cells=cells, timings=timings, effects=effects, **tables)


def _reserve(parent: Path, revision: str) -> Path:
    """Use exclusive directories for each generation, even for the same commit."""
    if parent.resolve() != parent or parent.is_symlink():
        raise ValueError("Keep analyses under the separate local results tree")
    parent.mkdir(exist_ok=True, parents=True)
    for i in range(1, 10000):
        folder = parent / f"m7-{revision[:12]}-{i:02d}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise FileExistsError("No free analysis directory")


def _save_tables(folder, tables):
    folder.mkdir()
    for name, rows in tables.items():
        if not rows:
            raise ValueError(f"Empty results in accepted run for {name}")
        flat = [
            {k: " ".join(v) if isinstance(v, list) else v for k, v in row.items()}
            for row in rows
        ]
        _csv(folder / f"{name}.csv", flat)
    write_json(folder / "analysis.json", label=LABEL, **tables)


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["analyse"])
    parser.parse_args()
    if (
        _git("status", "--porcelain")
        or _git("ls-files", "--", "results/analysis")
        or not _git("check-ignore", "results/analysis/probe")
    ):
        raise RuntimeError("Require clean checkout and ignored analysis destination")
    run_analysis(_git("rev-parse", "HEAD"))


def run_analysis(revision):
    from .analysis_figures import export
    from .analysis_report import write_report

    before = verify_source(SOURCE)
    try:
        tables = reconstruct(SOURCE)
        folder = _reserve(OUTPUT, revision)
        _save_tables(folder / "tables", tables)
        export(folder / "figures", tables)
        write_report(folder, tables, revision, RUN)
    finally:
        if verify_source(SOURCE) != before:
            raise ValueError("The source tree changed during analysis")
    write_json(
        folder / "manifest.json",
        label=LABEL,
        source_run=RUN,
        source_commit=EXECUTION,
        analysis_commit=revision,
        inventory_sha256=INVENTORY,
        verified_files=86,
        source_unchanged=True,
        counts={k: len(v) for k, v in tables.items()},
        plots_checked=True,
        comparisons_match=True,
        discordance_matches=True,
        order_independent=True,
    )
    seal(folder, label=LABEL)
    print(folder)


if __name__ == "__main__":
    main()

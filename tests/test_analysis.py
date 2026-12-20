"""Synthetic checks of analysis inputs, output protection and plotted data."""

import csv
import json
from copy import deepcopy

import pytest

from mri_denoising import analysis
from mri_denoising.analysis_figures import PANELS, profiles, runtime
from mri_denoising.analysis_stats import METRICS, analyse

CODES = ("U", "G1", "G2", "M1", "M2", "N1", "N2")
LEVELS = (1, 3, 5, 7, 9)


def test_inventory_is_pinned_non_destructive_and_complete(tmp_path, monkeypatch):
    source = tmp_path.resolve()
    inventory = source / "checksums.json"
    files = [source / str(i) for i in range(86)]
    for path in files:
        path.write_text(path.name)
    expected = {p.name: analysis.sha256(p) for p in files}
    inventory.write_text(json.dumps({"sha256": expected}))
    monkeypatch.setattr(analysis, "INVENTORY", analysis.sha256(inventory))
    first = analysis.verify_source(source)
    assert analysis.verify_source(source) == first
    assert {p.name: analysis.sha256(p) for p in files} == expected
    (source / ".DS_Store").write_text("test")
    assert analysis.verify_source(source) != first
    files[0].write_text("changed")
    with pytest.raises(ValueError, match="Changed source"):
        analysis.verify_source(source)
    files[0].unlink()
    with pytest.raises(ValueError, match="Missing experimental"):
        analysis.verify_source(source)
    inventory.write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        analysis.verify_source(source)


def test_separate_output_directories_cannot_overwrite_or_follow_links(tmp_path):
    parent = tmp_path.resolve() / "analysis"
    first = analysis._reserve(parent, "a" * 40)
    (first / "saved").write_text("keep")
    other = analysis._reserve(parent, "a" * 40)
    assert other.parent == first.parent == parent
    assert other != first and (first / "saved").read_text() == "keep"
    link = tmp_path / "redirect"
    link.symlink_to(first, target_is_directory=True)
    with pytest.raises(ValueError, match="separate"):
        analysis._reserve(link, "b" * 40)


def test_timing_precision_median_and_power_checks():
    sample = dict(power="Battery Power", power_mode={"lowpowermode": "1"})
    record = dict(
        position=1,
        elapsed_ns=[300000001, 100000001, 200000001],
        elapsed_seconds=[0.300000001, 0.100000001, 0.200000001],
        median_seconds=0.200000001,
        before=sample,
        after=sample,
    )
    saved = deepcopy(record)
    row = analysis._timing("n01-G1", record)
    assert saved == record
    assert [row[f"repeat_{i}_s"] for i in (1, 2, 3)] == saved["elapsed_seconds"]
    assert row["median_seconds"] == 0.200000001
    assert row["range_seconds"] == 0.300000001 - 0.100000001
    for invalid in (
        dict(elapsed_ns=[1, 2]),
        dict(elapsed_ns=[1, 2, False]),
        dict(elapsed_seconds=[0.3, 0.1, 0.2]),
        dict(median_seconds=0.2),
        dict(before=sample | {"power": "AC"}),
        dict(after=sample | {"power_mode": {"lowpowermode": "0"}}),
    ):
        with pytest.raises(ValueError):
            analysis._timing("n01-G1", record | invalid)


@pytest.fixture
def cells():
    return [
        dict(
            noise=n,
            code=code,
            evaluation_id=f"n{n:02d}-{code}",
            median_seconds=i / 10 if i else None,
            **{m: (n * 100 + i * 10 + j) / 1000 for j, m in enumerate(METRICS)},
        )
        for n in LEVELS
        for i, code in enumerate(CODES)
    ]


def test_discordant_effects_and_lossless_tables(tmp_path, cells):
    cells[1]["boundary_mae"] = 0.012345678901234567
    tables = analyse(cells)
    effects = analysis.effect_sizes(cells, tables["controls"], tables["discordance"])
    assert len(effects) == 30 * len(METRICS)
    row = next(r for r in effects if r["metric"] == "boundary_mae")
    delta = cells[1]["boundary_mae"] - cells[0]["boundary_mae"]
    assert row["control"] == cells[0]["boundary_mae"]
    assert row["filtered"] == cells[1]["boundary_mae"]
    assert row["delta"] == -row["absolute_delta"] == delta
    assert row["relative_error_percent"] == 100 * delta / row["control"]
    assert effects[0]["discordant_for_score"] and not row["discordant_for_score"]
    assert effects[0]["relative_error_percent"] is None
    folder = tmp_path / "tables"
    analysis._save_tables(folder, dict(effects=effects, **tables))
    with (folder / "effects.csv").open(newline="") as stream:
        for saved, original in zip(csv.DictReader(stream), effects, strict=True):
            for key in ("filtered", "control", "delta", "absolute_delta"):
                assert float(saved[key]) == original[key]
            if original["relative_error_percent"] is None:
                assert saved["relative_error_percent"] == "NA"
    assert (
        json.loads((folder / "analysis.json").read_text())["effects"][0][
            "relative_error_percent"
        ]
        == "NA"
    )


def test_profile_points_recover_all_cells_in_both_panels(cells):
    for n, panels in enumerate(PANELS, 1):
        figure = profiles(cells[::-1], n)
        for ax, (field, _, _) in zip(figure.axes, panels, strict=True):
            by_code = {line.get_label(): line for line in ax.lines}
            for code in CODES:
                assert tuple(by_code[code].get_xdata()) == LEVELS
                assert list(by_code[code].get_ydata()) == [
                    c[field] for c in cells if c["code"] == code
                ]
    with pytest.raises(ValueError, match="five noise"):
        profiles(cells[1:], 1)


def test_runtime_points_keep_all_repetitions_and_medians_in_noise_order(cells):
    rows = [
        dict(
            evaluation_id=c["evaluation_id"],
            repeat_1_s=i + 2,
            repeat_2_s=i + 1,
            repeat_3_s=i + 3,
            median_seconds=i + 2,
        )
        for i, c in enumerate(cells)
        if c["code"] != "U"
    ]
    fig = runtime(rows[::-1])
    for n, ax in zip(LEVELS, fig.axes, strict=True):
        assert ax.get_yscale() == "log"
        assert [t.get_text() for t in ax.get_xticklabels()] == list(CODES[1:])
        assert len(ax.lines) == 12
        for i, code in enumerate(CODES[1:]):
            key = f"n{n:02d}-{code}"
            row = next(r for r in rows if r["evaluation_id"] == key)
            dots, bar = ax.lines[2 * i : 2 * i + 2]
            assert list(dots.get_ydata()) == [row[f"repeat_{j}_s"] for j in (1, 2, 3)]
            assert list(bar.get_ydata()) == [row["median_seconds"]] * 2
    with pytest.raises(ValueError, match="distinct"):
        runtime(rows[:-1] + [rows[0]])


def test_report_uses_each_discordant_cell_once_and_all_comparisons(tmp_path, cells):
    from mri_denoising.analysis_report import write_report

    tables = analyse(cells)
    timings = [
        {
            "evaluation_id": c["evaluation_id"],
            "position": i,
            "repeat_1_s": c["median_seconds"],
            "repeat_2_s": c["median_seconds"],
            "repeat_3_s": c["median_seconds"],
            "median_seconds": c["median_seconds"],
            "range_seconds": 0,
        }
        for i, c in enumerate((c for c in cells if c["code"] != "U"), 1)
    ]
    effects = analysis.effect_sizes(cells, tables["controls"], tables["discordance"])
    write_report(
        tmp_path,
        dict(cells=cells, timings=timings, effects=effects, **tables),
        "synthetic",
        "test",
    )
    report = (tmp_path / "report.md").read_text()
    for row in tables["controls"] + tables["strengths"]:
        pair = f"| {row['evaluated']} | {row['baseline']} |"
        assert report.count(pair) == 1
    assert report.count("#### n") == 30
    assert report.count("30/30") == 4
    assert "0 of 15 defined pairs" in report
    assert (tmp_path / "captions.md").read_text().count("**Figure ") == 7

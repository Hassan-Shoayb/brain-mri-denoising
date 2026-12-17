"""Read-only 5% reproduction checks against a synthetic local inventory."""

import hashlib
import json
import math

import pytest

from mri_denoising import full_reproduction as repro
from mri_denoising.filter_config import EXPERIMENT_CONFIG
from mri_denoising.pilot import APPROVED, CELLS


def _save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def records(tmp_path, monkeypatch):
    historical, full = tmp_path / "pilot", tmp_path / "full"
    historical.mkdir()
    (full / "cells").mkdir(parents=True)
    monkeypatch.setattr(repro, "PILOT_FOLDER", historical)
    _save(
        historical / "manifest.json",
        dict(
            status="technical checks passed",
            cell_order=CELLS,
            run_id=repro.PILOT_ID,
            commit=repro.PILOT_COMMIT,
            sha256=APPROVED,
        ),
    )
    preflight = {
        "config_yaml": EXPERIMENT_CONFIG.read_text(),
        "input_checks": {"source_sha256": {"archive": "a" * 64}},
        "array_sha256": {"noisy": "b" * 64},
    }
    _save(historical / "preflight.json", preflight)
    preflight["array_sha256"]["noise_9"] = "c" * 64
    _save(full / "preflight.json", preflight)
    for i, key in enumerate(CELLS):
        record = {
            "evaluation_id": key,
            "verification": {
                "output_float64_sha256": str(i) * 64,
                "counts": {"pairs": 1},
            },
            "measurements": {
                "data_range": 1.0,
                "volume": {"primary": {"psnr": "+inf"}, "signed_contrast_bias": -0.0},
                "slices": [{"index": z, "boundary_mae": "NA"} for z in range(181)],
            },
        }
        _save(historical / f"{key}.json", record)
        _save(full / "cells" / f"{key}.json", record | {"timing": i + 1})

    def pair(a, b):
        return {
            "evaluated": a,
            "baseline": b,
            "changes": {"primary_psnr": {"delta": "-inf", "direction": "decrease"}},
        }

    controls = [pair(key, CELLS[0]) for key in CELLS[1:]]
    strengths = [pair(CELLS[i], CELLS[i - 1]) for i in (2, 4, 6)]
    _save(historical / "comparisons.json", dict(controls=controls, strengths=strengths))
    controls.reverse()
    controls.append(pair("n01-G1", "n01-U"))
    _save(full / "comparisons.json", dict(controls=controls, strengths=strengths))
    # Stand-ins for the six figure files and one Markdown table.
    for i in range(7):
        (historical / f"artifact-{i}.txt").write_text("synthetic")
    inventory = historical / "checksums.json"
    _save(inventory, {"sha256": {p.name: _digest(p) for p in historical.iterdir()}})
    monkeypatch.setattr(repro, "INVENTORY_SHA256", _digest(inventory))
    return historical, full


def test_exact_including_tokens_and_reordered_pairs_excluding_runtime(records):
    historical, full = records
    before = {p: _digest(p) for p in historical.iterdir()}
    report = repro.compare_pilot(full)
    assert report["passed"] and report["runtime_excluded"]
    assert report["differences"] == []
    assert report["max_absolute_difference"] == 0.0
    assert report["pilot"]["verified_files"] == 17
    assert report["cells_checked"] == report["output_hashes_checked"] == 7
    assert report["slices_checked"] == 1267
    assert report["paired_comparisons_checked"] == 9
    assert {p: _digest(p) for p in historical.iterdir()} == before


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("checksums.json", "inventory changed"),
        ("artifact-2.txt", "artifact missing or changed"),
        ("n05-M1.json", "artifact missing or changed"),
        ("failure.json", "Incomplete historical pilot"),
    ],
)
def test_reject_altered_historical_inventory_or_contents(records, name, message):
    historical, full = records
    _save(historical / name, {})
    with pytest.raises(ValueError, match=message):
        repro.compare_pilot(full)


def test_report_exact_fields_for_input_output_count_and_numerical_changes(records):
    _, full = records
    preflight = full / "preflight.json"
    source = json.loads(preflight.read_text())
    source["array_sha256"]["noisy"] = "e" * 64
    source["input_checks"]["source_sha256"]["archive"] = "f" * 64
    _save(preflight, source)
    path = full / "cells/n05-G1.json"
    cell = json.loads(path.read_text())
    cell["evaluation_id"] = "n01-G1"
    cell["verification"]["output_float64_sha256"] = "d" * 64
    cell["verification"]["counts"]["pairs"] = 2
    m = cell["measurements"]
    m["data_range"] = math.nextafter(1.0, 2.0)
    m["volume"]["primary"]["psnr"] = "-inf"
    m["volume"]["signed_contrast_bias"] = 0.0
    m["slices"][180]["boundary_mae"] = 0.0
    _save(path, cell)
    report = repro.compare_pilot(full)
    assert not report["passed"]
    assert report["max_absolute_difference"] == 1
    assert {entry["field"] for entry in report["differences"]} == {
        "arrays.noisy",
        "sources.archive",
        "n05-G1.evaluation_id",
        "n05-G1.output_float64_sha256",
        "n05-G1.counts.pairs",
        "n05-G1.measurements.data_range",
        "n05-G1.measurements.volume.primary.psnr",
        "n05-G1.measurements.volume.signed_contrast_bias",
        "n05-G1.measurements.slices[180].boundary_mae",
    }


def test_report_changed_directions_deltas_and_missing_or_duplicated_pairs(records):
    _, full = records
    path = full / "comparisons.json"
    records = json.loads(path.read_text())
    records["controls"][0]["changes"]["primary_psnr"] = dict(
        delta="NA", direction="tie"
    )
    records["strengths"][1] = records["strengths"][0]
    _save(path, records)
    report = repro.compare_pilot(full)
    assert not report["passed"]
    assert {entry["field"] for entry in report["differences"]} == {
        "controls.n05-N2 vs n05-U[0].primary_psnr.delta",
        "controls.n05-N2 vs n05-U[0].primary_psnr.direction",
        "strengths.n05-G2 vs n05-G1.length",
        "strengths.n05-M2 vs n05-M1",
    }

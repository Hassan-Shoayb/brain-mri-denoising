"""Synthetic-only tests. No source files, acquisition or pilot command execution."""

import json
from dataclasses import replace
from math import inf

import numpy as np
import pytest
import yaml

from mri_denoising import pilot, pilot_outputs, pilot_run
from mri_denoising.brainweb import sha256
from mri_denoising.filters import filter_volume
from mri_denoising.metrics import Evaluation
from mri_denoising.pilot_inputs import PilotInputs
from mri_denoising.regions import build_regions


def test_restricted_design_and_production_entry_point_is_off_limits_to_pytest():
    design = pilot.authorise()
    assert len(design["matrix"]) == 5 and design["protocol"]["revision"] == 2
    assert design["protocol"]["execution_authorised"] is False
    assert tuple(design["pilot"]["cells"]) == pilot.CELLS
    assert len(set(pilot.CELLS)) == 7
    with pytest.raises(RuntimeError, match="Tests cannot launch"):
        pilot.main(["run-5pct"])
    for args in ([], ["full"], ["run-1pct"], ["run-5pct", "--method", "G1"]):
        with pytest.raises(SystemExit) as rejected:
            pilot.main(args)
        assert rejected.value.code == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol.execution_authorised", True),
        ("pilot.authorised", False),
        ("pilot.noise_percent", 7),
        ("pilot.reference_noise_percent", 5),
        ("pilot.cells", list(pilot.CELLS[1:])),
        ("pilot.cells", [*pilot.CELLS, "n05-G3"]),
        ("pilot.cells", [*pilot.CELLS[:-1], "n05-M1"]),
        ("pilot.cells", [*pilot.CELLS[:-1], "n03-N2"]),
        ("methods.gaussian.variants.G1.sigma", 0.6),
        ("methods.median.variants.M2.size", [7, 7]),
        ("methods.nlm.variants.N2.h", 45),
        ("evaluation.ssim.kwargs.K2", 0.04),
        ("comparison.tie.atol", 1e-8),
        ("runtime.execution_order.seed", 43),
    ],
)
def test_changed_pilot_or_scientific_settings_are_rejected(tmp_path, field, value):
    design = pilot.authorise()
    *parents, name = field.split(".")
    entry = design
    for key in parents:
        entry = entry[key]
    entry[name] = value
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(design, sort_keys=False))
    with pytest.raises(ValueError, match="authorised|approved"):
        pilot.authorise(path)


def test_exclusive_run_directory_and_missing_value_round_trip(tmp_path):
    folder = pilot._reserve(tmp_path, "example")
    with pytest.raises(FileExistsError):
        pilot._reserve(tmp_path, "example")
    with pytest.raises(ValueError):
        pilot._reserve(tmp_path, "../escape")
    path = folder / "values.json"
    values = (None, inf, -inf, 1.0000000000000002, -0.0)
    saved = pilot_outputs.write_json(path, values=values)
    assert saved["values"][:3] == ["NA", "+inf", "-inf"]
    assert pilot_outputs._decode(saved["values"]) == values
    with pytest.raises(FileExistsError):
        pilot_outputs.write_json(path, values=[1])
    assert json.loads(path.read_text()) == saved


def _synthetic(depth):
    z, y, x = np.indices((depth, 13, 15))
    reference = (3 * z + 7 * y + x).astype(np.float64)
    noisy = reference.copy()
    noisy[:, 6, 7] += 30  # Fixed impulse, no simulated noise.
    labels = np.zeros(reference.shape, dtype=np.uint8)
    labels[1:, 6, 6:9] = [3, 2, 3]
    labels[1:, 7, 9] = 2
    regions = build_regions(labels)
    for a in (reference, noisy, labels, *regions.masks().values(), regions.pairs):
        a.setflags(write=False)
    return PilotInputs(
        reference,
        noisy,
        labels,
        regions,
        {"inspection_indices": [1, 2, 3], "source_sha256": {}},
    )


def test_seven_synthetic_cells_start_from_one_input_and_preserve_every_plane(
    tmp_path, monkeypatch
):
    inputs = _synthetic(181)
    order = []

    def watched(volume, code):
        assert volume is inputs.noisy
        order.append(code)
        return filter_volume(volume, code)

    def fake_figures(folder, planes, regions):
        assert tuple(planes) == ("reference", *pilot.CELLS)
        assert regions is inputs.regions
        np.testing.assert_array_equal(planes["n05-U"], inputs.noisy[[1, 2, 3]])
        for name in pilot_run.FILES:
            (folder / name).write_bytes(b"synthetic placeholder")
        return {}

    monkeypatch.setattr(pilot_run, "filter_volume", watched)
    monkeypatch.setattr(pilot_run, "make_figures", fake_figures)
    monkeypatch.setattr(pilot_run, "verify_sources", lambda: {})
    monkeypatch.setattr(pilot_run, "_clean_commit", lambda: "synthetic")
    pilot_run.execute(tmp_path, {"commit": "synthetic"}, {}, inputs)
    assert order == ["U", "G1", "G2", "M1", "M2", "N1", "N2"]
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["label"] == pilot.LABEL
    assert saved["totals"] == {
        "volume_records": 7,
        "slice_records": 1267,
        "control_comparisons": 6,
        "strength_comparisons": 3,
    }
    checksums = json.loads((tmp_path / "checksums.json").read_text())["sha256"]
    assert all(sha256(tmp_path / name) == value for name, value in checksums.items())
    assert len([name for name in checksums if name.startswith("n05-")]) == 7
    for key in pilot.CELLS:
        payload = json.loads((tmp_path / f"{key}.json").read_text())
        assert payload["evaluation_id"] == key and payload["label"] == pilot.LABEL
        slices = payload["measurements"]["slices"]
        assert [s["index"] for s in slices] == list(range(181))
        assert slices[0]["primary"]["mse"] == "NA"
        assert slices[0]["secondary"]["mse"] > 0
    changes = json.loads((tmp_path / "comparisons.json").read_text())
    assert all(c["baseline"] == "n05-U" for c in changes["controls"])
    assert len(changes["strengths"]) == 3


def test_incomplete_and_mismatched_saved_records(tmp_path):
    inputs = _synthetic(181)
    result = Evaluation(inputs.reference, inputs.labels).measure(inputs.noisy)
    cells = dict.fromkeys(pilot.CELLS, result)
    for ids in (pilot.CELLS[1:], pilot.CELLS[:-1], (*pilot.CELLS, "n01-U")):
        with pytest.raises(ValueError, match="pilot cells"):
            pilot_outputs.summarise(tmp_path, dict.fromkeys(ids, result))
    for indices in (result.slices[:-1], result.slices[:1] * 181):
        bad = replace(result, slices=indices)
        with pytest.raises(ValueError, match="slices"):
            pilot_outputs.summarise(tmp_path, cells | {"n05-U": bad})
    pilot_outputs.save_cell(tmp_path, "n05-U", result, {})
    with pytest.raises(FileExistsError):
        pilot_outputs.save_cell(tmp_path, "n05-U", result, {})
    path = tmp_path / "n05-U.json"
    path.write_text(path.read_text().replace("n05-U", "n05-G1"))
    with pytest.raises(ValueError, match="mismatch"):
        pilot_outputs.summarise(tmp_path, cells)


@pytest.mark.parametrize("key", ["n05-G3", "n01-U", "n03-M1", "n07-G2", "n09-N1"])
def test_no_unauthorised_filter_can_start(key, monkeypatch):
    monkeypatch.setattr(pilot_run, "filter_volume", lambda *args: pytest.fail())
    with pytest.raises(ValueError, match="Unapproved"):
        pilot_run._filtered(np.ones((4, 13, 15)), key, [1, 2, 3])


def test_changed_input_wrong_planes_and_control_fail_before_acceptance(monkeypatch):
    inputs = _synthetic(4)
    array = inputs.noisy
    for corrupted in (
        array[::-1].copy(),
        array[:-1].copy(),
        array.astype(np.float32),
        np.full_like(array, np.nan),
        array,
    ):
        monkeypatch.setattr(
            pilot_run, "filter_volume", lambda *args, bad=corrupted: bad
        )
        with pytest.raises(ValueError):
            pilot_run._filtered(array, "n05-U", [1, 2, 3])
    monkeypatch.setattr(pilot_run, "filter_volume", lambda x, code: x.copy())
    with pytest.raises(ValueError, match="plane mismatch"):
        pilot_run._filtered(array, "n05-G1", [1, 2, 3])
    before = pilot_run._fingerprints(inputs)
    inputs.regions.pairs.setflags(write=True)
    with pytest.raises(ValueError, match="read-only"):
        pilot_run._fingerprints(inputs)
    inputs.regions.pairs.fill(0)
    inputs.regions.pairs.setflags(write=False)
    assert before != pilot_run._fingerprints(inputs)


def test_failure_preserves_prior_cells_and_identifies_affected_id(
    tmp_path, monkeypatch
):
    inputs = _synthetic(4)

    def interrupted(volume, code):
        if code == "G1":
            raise ValueError("synthetic interruption")
        return filter_volume(volume, code)

    monkeypatch.setattr(pilot_run, "filter_volume", interrupted)
    progress = {}
    with pytest.raises(ValueError, match="synthetic interruption"):
        pilot_run.execute(tmp_path, {}, progress, inputs)
    assert progress["cell"] == "n05-G1"
    assert (tmp_path / "n05-U.json").is_file()
    assert not (tmp_path / "manifest.json").exists()

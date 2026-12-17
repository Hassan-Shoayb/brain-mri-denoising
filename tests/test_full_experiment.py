"""Milestone 6 execution tests. All input arrays and clock values are synthetic."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from mri_denoising import benchmark, full_experiment, full_run, pilot, pilot_figures
from mri_denoising.pilot_inputs import PilotInputs
from mri_denoising.regions import build_regions
from mri_denoising.volumes import EXPECTED_AFFINE


def test_separate_authorisation_and_cli(tmp_path):
    state, design = full_experiment.authorise()
    assert state["full_execution_authorised"] is True
    assert state["quality_output"] == "first_timed_repetition"
    assert design == pilot.authorise()
    assert design["protocol"]["execution_authorised"] is False
    changed = tmp_path / "permission.yaml"
    for key, value in (
        ("full_execution_authorised", False),
        ("quality_output", "best"),
    ):
        changed.write_text(yaml.safe_dump(state | {key: value}))
        with pytest.raises(ValueError, match="authorisation"):
            full_experiment.authorise(permission=changed)
    with pytest.raises(RuntimeError, match="Tests cannot"):
        full_experiment.main(["run-35"])
    for args in ([], ["run-5pct"], ["run-35", "--noise", "5"]):
        with pytest.raises(SystemExit):
            full_experiment.main(args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset.reference_noise_percent", 5),
        ("dataset.input_noise_percent", [1, 2, 5, 7, 9]),
        ("methods.nlm.variants.N2.h", 41),
        ("matrix.3.G1", "n03-G2"),
        ("matrix.9.M1", "n09-X"),
        ("matrix.1", {}),
        ("runtime.execution_order.seed", 43),
        ("protocol.software.numpy", "2.0.0"),
    ],
)
def test_no_scientific_or_execution_overrides(tmp_path, field, value):
    _, design = full_experiment.authorise()
    node = design
    *path, key = field.split(".")
    for part in path:
        node = node[int(part) if part.isdigit() else part]
    node[int(key) if key.isdigit() else key] = value
    spec = tmp_path / "design.yaml"
    spec.write_text(yaml.safe_dump(design, sort_keys=False))
    with pytest.raises(ValueError):
        full_experiment.authorise(specification=spec)


def test_wrong_installed_library(monkeypatch):
    monkeypatch.setattr(pilot.platform, "python_version", lambda: "3.11.15")
    monkeypatch.setattr(pilot, "version", lambda _: "wrong")
    with pytest.raises(ValueError, match="version"):
        full_experiment._environment()


def test_output_protection(tmp_path, monkeypatch):
    parent = tmp_path.resolve() / "local"
    pilot._reserve(parent, "original")
    with pytest.raises(FileExistsError):
        pilot._reserve(parent, "original")
    link = tmp_path / "link"
    link.symlink_to(parent)
    with pytest.raises(ValueError, match="local results"):
        full_experiment._storage(link)
    monkeypatch.setattr(pilot, "_command", lambda *args: "")
    with pytest.raises(ValueError, match="ignored"):
        full_experiment._storage(parent)
    monkeypatch.setattr(
        pilot, "_command", lambda *a: a[-1] if "check-ignore" in a else ""
    )
    monkeypatch.setattr(
        full_experiment.shutil, "disk_usage", lambda p: SimpleNamespace(free=10)
    )
    with pytest.raises(OSError, match="Insufficient"):
        full_experiment._storage(parent)


def test_preserve_failed_cell(tmp_path, monkeypatch):
    def failure(folder, run, progress, *args):
        (folder / "earlier.json").write_text("{}")
        progress.update(stage="filter", cell="n03-M2")
        raise ValueError("synthetic failure")

    monkeypatch.setattr(full_run, "execute", failure)
    monkeypatch.setattr(pilot, "_command", lambda *args: "")
    monkeypatch.setattr(pilot, "_clean_commit", lambda: "test")
    monkeypatch.setattr(pilot, "_software_checks", lambda: {})
    monkeypatch.setattr(full_experiment, "_environment", lambda: {})
    run = {"commit": "test", "environment": {"workers": 1}}
    with pytest.raises(ValueError, match="synthetic failure"):
        full_experiment._guarded_run(tmp_path, run, *full_experiment.authorise())
    saved = json.loads((tmp_path / "failure.json").read_text())
    assert saved["progress"] == {"stage": "filter", "cell": "n03-M2"}
    assert saved["run"] == run
    assert (
        saved["exception"] == "ValueError" and saved["message"] == "synthetic failure"
    )
    assert (tmp_path / "earlier.json").read_text() == "{}"


def _synthetic():
    z, y, x = np.indices((181, 11, 13))
    reference = (3 * z + 7 * y + x).astype(np.float64)
    labels = np.zeros_like(reference, dtype=np.uint8)
    labels[1:, 5, 5:9] = (3, 2, 3, 3)
    regions = build_regions(labels)
    noisy = {n: reference + n for n in full_experiment.NOISE}
    for a in (
        reference,
        labels,
        *regions.masks().values(),
        regions.pairs,
        *noisy.values(),
    ):
        a.setflags(write=False)
    geometry = {
        "affine_mm": EXPECTED_AFFINE.tolist(),
        "voxel_spacing_mm": [1.0, 1.0, 1.0],
        "orientation": list("SAR"),
        "axis_names": ["zspace", "yspace", "xspace"],
    }
    return PilotInputs(
        reference,
        noisy[5],
        labels,
        regions,
        {
            "source_sha256": {},
            "volumes": {"reference": geometry},
            "inspection_indices": [62, 92, 122],
        },
    ), noisy


def test_synthetic_matrix_and_lossless_archives(tmp_path, monkeypatch):
    inputs, noisy = _synthetic()
    state, design = full_experiment.authorise()
    history = {"commit": state["pilot_commit"], "run_id": state["pilot_run"]}
    monkeypatch.setattr(full_run, "verify_pilot", lambda: history)
    monkeypatch.setattr(full_run, "compare_pilot", lambda folder: {"passed": True})
    monkeypatch.setattr(full_run, "_sources", lambda *a: (inputs, noisy))
    monkeypatch.setattr(full_run.pilot_inputs, "verify_sources", lambda: {})
    monkeypatch.setattr(full_run, "_clean_commit", lambda: "test")
    monkeypatch.setattr(full_run, "conditions", lambda: {"power": "synthetic"})
    monkeypatch.setattr(pilot_figures, "DPI", 20)
    ticks = iter(range(180))
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))
    run = {
        "commit": "test",
        "sha256": {
            **pilot.APPROVED,
            "configs/full_experiment.yaml": full_experiment.PERMISSION_SHA,
        },
    }
    full_run.execute(tmp_path, run, {}, state, design)
    assert next(ticks, None) is None

    def read(name):
        return json.loads((tmp_path / f"{name}.json").read_text())

    manifest = read("manifest")
    assert manifest["totals"]["volume_records"] == 35
    assert manifest["totals"]["slice_records"] == 6335
    assert manifest["execution_order"][5:] == read("order")["shuffled"]
    assert manifest["display"]["maximum"] == noisy[9][92].max()
    assert manifest["display"]["minimum"] == inputs.reference[92].min()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5
    assert len(list((tmp_path / "volumes").glob("*.npz"))) == 30
    for key in manifest["execution_order"]:
        cell = read(f"cells/{key}")
        n = int(key[1:3])
        assert cell["input_float64_sha256"] == full_run._digest(noisy[n])
        assert cell["verification"]["matched_slice_indices"] == [62, 92, 122]
        if key.endswith("-U"):
            assert cell["timing"] == "NA"
            assert cell["measurements"]["volume"]["secondary"]["mse"] == n**2
        else:
            assert cell["timing"]["elapsed_ns"] == [1] * 3
            with np.load(
                tmp_path / f"volumes/{key}.npz", allow_pickle=False
            ) as archive:
                assert archive["evaluation_id"] == key
                assert (
                    full_run._digest(archive["data"])
                    == cell["timing"]["output_sha256"][1]
                )
                np.testing.assert_array_equal(archive["affine_mm"], EXPECTED_AFFINE)
    assert len(read("comparisons")["controls"]) == 30
    assert len(read("comparisons")["strengths"]) == 15
    assert "verification.json" in read("checksums")["sha256"]


def test_wrong_control_and_inconsistent_planes(monkeypatch):
    inputs, noisy = _synthetic()
    monkeypatch.setattr(full_run, "filter_volume", lambda *args: noisy[3].copy())
    with pytest.raises(ValueError, match="Control"):
        full_run._filter(inputs.noisy, "U", 0, (62, 92, 122))
    monkeypatch.setattr(full_run, "filter_slice", lambda *args: noisy[3][62])
    with pytest.raises(ValueError, match="slice mismatch"):
        full_run._filter(noisy[3], "U", 0, (62, 92, 122))

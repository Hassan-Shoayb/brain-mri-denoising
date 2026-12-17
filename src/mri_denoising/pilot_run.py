"""Sequential seven-cell orchestration, entered only after the software checks."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .filter_config import EXPERIMENT_CONFIG
from .filters import filter_slice, filter_volume
from .metrics import Evaluation
from .pilot import CELLS, _clean_commit, authorise
from .pilot_checks import check_measurements
from .pilot_figures import FILES, make_figures
from .pilot_inputs import PilotInputs, verify_sources
from .pilot_outputs import save_cell, seal, summarise, write_json


def _digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def _fingerprints(inputs: PilotInputs) -> dict:
    arrays = {
        "reference": inputs.reference,
        "noisy": inputs.noisy,
        "labels": inputs.labels,
        **inputs.regions.masks(),
        "pairs": inputs.regions.pairs,
    }
    if any(a.flags.writeable for a in arrays.values()):
        raise ValueError("All pilot input arrays must remain read-only")
    return {name: _digest(a) for name, a in arrays.items()}


def _filtered(noisy, key, indices):
    """Only the original noisy volume and the approved method reach the filter."""
    if key not in CELLS:
        raise ValueError("Unapproved pilot cell")
    code = key.split("-")[1]
    output = filter_volume(noisy, code)
    if (
        output.shape != noisy.shape
        or output.dtype != np.float64
        or not np.isfinite(output).all()
        or np.shares_memory(output, noisy)
    ):
        raise ValueError(f"Invalid filtered volume for {key}")
    if code == "U" and not np.array_equal(output, noisy):
        raise ValueError("Control differs from decoded noisy input")
    for z in indices:
        if not np.array_equal(output[z], filter_slice(noisy[z], code)):
            raise ValueError(f"Independent plane mismatch for {key} at index {z}")
    output.setflags(write=False)
    return output


def _cells(folder, inputs, progress, fingerprints):
    indices = tuple(inputs.evidence["inspection_indices"])
    context = Evaluation(inputs.reference, inputs.labels, inputs.regions)
    planes = {"reference": inputs.reference[list(indices)]}
    results = {}
    for key in CELLS:
        progress.update(stage="filter and verify planes", cell=key)
        authorise()
        print(f"Processing {key}", flush=True)
        output = _filtered(inputs.noisy, key, indices)
        progress["stage"] = "measurement and independent checks"
        result = context.measure(output)
        if result.data_range != context.data_range:
            raise ValueError("Reference range changed")
        checks = check_measurements(
            inputs.reference, output, inputs.regions, result, indices
        )
        if _fingerprints(inputs) != fingerprints:
            raise ValueError("In-memory source, mask or contact mutation")
        checks.update(
            inputs_unchanged=True,
            matched_slice_indices=list(indices),
            output_float64_sha256=_digest(output),
            exact_control_copy=True if key == "n05-U" else None,
        )
        progress["stage"] = "write and reload cell"
        save_cell(folder, key, result, checks)
        results[key] = result
        planes[key] = output[list(indices)]
        del output
    return results, planes


def execute(folder: Path, run: dict, progress: dict, inputs: PilotInputs):
    """Keep full filtered volumes transient and preserve completed cell records."""
    progress.update(stage="input fingerprints")
    fingerprints = _fingerprints(inputs)
    write_json(
        folder / "preflight.json",
        run=run,
        input_checks=inputs.evidence,
        array_sha256=fingerprints,
        config_yaml=EXPERIMENT_CONFIG.read_text(),
    )
    results, planes = _cells(folder, inputs, progress, fingerprints)
    progress.clear()
    progress.update(stage="comparisons and inspection")
    totals = summarise(folder, results)
    images = folder / "figures"
    images.mkdir()
    display = make_figures(images, planes, inputs.regions)
    if sorted(p.name for p in images.iterdir()) != sorted(FILES):
        raise ValueError("Incomplete inspection figures")

    progress["stage"] = "final integrity"
    if (
        verify_sources() != inputs.evidence["source_sha256"]
        or _fingerprints(inputs) != fingerprints
        or _clean_commit() != run["commit"]
    ):
        raise ValueError("Pilot inputs or implementation changed during execution")
    authorise()
    write_json(
        folder / "manifest.json",
        **run,
        completed_utc=datetime.now(UTC).isoformat(),
        status="technical checks passed",
        totals=totals,
        display=display,
        inputs_unchanged=True,
        preflight="preflight.json",
        cells=[f"{key}.json" for key in CELLS],
        comparisons="comparisons.json",
        tables="tables.md",
    )
    seal(folder)

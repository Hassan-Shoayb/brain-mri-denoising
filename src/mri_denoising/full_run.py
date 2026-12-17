"""Sequential execution of the locked matrix with one reference context."""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import benchmark, brainweb, full_tables, pilot_inputs
from .config import load_config
from .filter_config import EXPERIMENT_CONFIG
from .filters import filter_slice, filter_volume
from .full_experiment import LABEL, NOISE, PERMISSION, authorise, conditions
from .full_reproduction import compare_pilot, verify_pilot
from .metrics import Evaluation, valid_centre_count
from .pilot import _clean_commit
from .pilot_checks import check_measurements
from .pilot_outputs import _decode, seal, write_json
from .pilot_run import _digest, _fingerprints
from .volumes import validate_grid


def _sources(state, design):
    """Extend the offline pilot checks to retain all five read-only noisy inputs."""
    inputs = pilot_inputs.load_inputs()
    hashes = inputs.evidence["source_sha256"]
    if hashes[design["regions"]["archive"]] != state["region_archive_sha256"]:
        raise ValueError("Historical region archive hash changed")
    ref = inputs.evidence["volumes"]["reference"]
    folder = load_config().raw_data / "brainweb"
    records = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    noisy = {5: inputs.noisy}
    for n in NOISE:
        if n != 5:
            volume = pilot_inputs.load_source(n, folder, records, hashes)
            validate_grid(
                volume.data.shape,
                volume.affine,
                inputs.reference.shape,
                np.asarray(ref["affine_mm"]),
            )
            noisy[n] = volume.data
    inputs.evidence["noisy_sources"] = {
        str(n): records[brainweb.filename(n)] for n in NOISE
    }
    centres = {
        "tissue": int(inputs.regions.combined[:, 5:-5, 5:-5].sum()),
        "whole": valid_centre_count(inputs.reference.shape),
    }
    if centres != {"tissue": 1_577_689, "whole": 6_406_857}:
        raise ValueError("Unexpected native SSIM centre counts")
    inputs.evidence["ssim_centres"] = centres
    if pilot_inputs.verify_sources() != hashes:
        raise ValueError("Source files changed during preflight")
    return inputs, noisy


def _identities(inputs, noisy):
    if set(noisy) != set(NOISE) or noisy[5] is not inputs.noisy:
        raise ValueError("Incorrect source conditions")
    if any(a.flags.writeable for a in noisy.values()):
        raise ValueError("Expected read-only decoded inputs")
    hashes = _fingerprints(inputs)
    for n in NOISE:
        hashes[f"n{n:02d}"] = hashes["noisy"] if n == 5 else _digest(noisy[n])
    return hashes


def _save_volume(path, key, output, reference):
    """Archive the first timed result with the unchanged native grid and identity."""
    fields = {
        "evaluation_id": key,
        "data": output,
        "affine_mm": reference["affine_mm"],
        "dimensions": reference["axis_names"],
        "orientation": reference["orientation"],
        "voxel_spacing_mm": reference["voxel_spacing_mm"],
    }
    with path.open("xb") as stream:
        np.savez(stream, **fields)
    with np.load(path, allow_pickle=False) as saved:
        for name, expected in fields.items():
            value = saved[name]
            if value.dtype != np.asarray(expected).dtype or not np.array_equal(
                value, expected
            ):
                raise ValueError(f"Lossless volume check failed for {key} {name}")
    return brainweb.sha256(path)


def _filter(original, code, position, indices):
    """Benchmark only the approved in-memory operation. Verify planes separately."""
    timing = None
    if code == "U":
        output = filter_volume(original, code)
        if not np.array_equal(output, original):
            raise ValueError("Control differs from its noisy source")
    else:
        before = conditions()
        output, timing = benchmark.benchmark_cell(original, code)
        timing.update(position=position, before=before, after=conditions())
        if _digest(output) != timing["output_sha256"][1]:
            raise ValueError("Returned output differs from timed pass one")
    if (
        output.shape != original.shape
        or output.dtype != np.float64
        or not np.isfinite(output).all()
        or np.shares_memory(output, original)
    ):
        raise ValueError("Invalid full-volume output")
    output.setflags(write=False)
    for z in indices:
        if not np.array_equal(output[z], filter_slice(original[z], code)):
            raise ValueError(f"Independent slice mismatch at index {z}")
    return output, timing


def _cells(folder, inputs, noisy, context, identities, order, progress):
    """Five untimed controls, followed by all 30 consecutive four-pass blocks."""
    matrix = authorise()[1]["matrix"]
    assignments = {
        key: (n, code) for n, row in matrix.items() for code, key in row.items()
    }
    controls = [row["U"] for row in matrix.values()]
    if len(order) != 30 or set(order) != set(assignments) - set(controls):
        raise ValueError("Incomplete or duplicate benchmark order")
    indices = tuple(inputs.evidence["inspection_indices"])
    reference = inputs.evidence["volumes"]["reference"]
    planes = {"reference": inputs.reference[indices[1]].copy()}
    results, timings, evidence = {}, {}, {}
    (folder / "cells").mkdir()
    (folder / "volumes").mkdir()
    for i, key in enumerate(controls + order, 1):
        progress.update(stage="filter and verify", cell=key)
        n, code = assignments[key]
        print(f"{i}/35  {key}", flush=True)
        authorise()
        original = noisy[n]
        source = identities[f"n{n:02d}"]
        if _digest(original) != source:
            raise ValueError("Decoded source changed before filtering")
        output, timing = _filter(original, code, i - len(controls), indices)
        progress.update(stage="measure and independently verify")
        result = context.measure(output)
        if result.data_range != context.data_range:
            raise ValueError("Reference range changed")
        checks = check_measurements(
            inputs.reference, output, inputs.regions, result, indices
        )
        if _identities(inputs, noisy) != identities:
            raise ValueError("Input, mask or contact mutation")
        checks.update(
            inputs_unchanged=True,
            matched_slice_indices=list(indices),
            output_float64_sha256=_digest(output),
            exact_control_copy=True if code == "U" else None,
        )
        progress.update(stage="save and verify records")
        if timing is not None:
            checks["archive_sha256"] = _save_volume(
                folder / "volumes" / f"{key}.npz", key, output, reference
            )
        path = folder / "cells" / f"{key}.json"
        saved = write_json(
            path,
            label=LABEL,
            evaluation_id=key,
            noise_percent=n,
            source=brainweb.filename(n),
            input_float64_sha256=source,
            measurements=result,
            timing=timing,
            verification=checks,
        )
        if saved["evaluation_id"] != key or _decode(saved["measurements"]) != asdict(
            result
        ):
            raise ValueError(f"Cell reload failed for {key}")
        results[key], timings[key], evidence[key] = result, timing, checks
        planes[key] = output[indices[1]].copy()
        del output
    return {key: results[key] for key in assignments}, timings, evidence, planes


def _maxima(evidence):
    """Maximum observed absolute discrepancies, grouped by quantity and unit."""
    values = {"ssim_window": []}
    for record in evidence.values():
        for key, check in record["direct_checks"].items():
            values.setdefault(key, []).append(check["absolute_difference"])
        values["ssim_window"].extend(
            window["absolute_difference"] for window in record["ssim_windows"]
        )
    return {key: max(errors) for key, errors in values.items()}


def execute(folder: Path, run: dict, progress: dict, state: dict, design: dict):
    """Preflight and run the complete design. Never append to an earlier run."""
    progress.update(stage="verify pilot and sources")
    historical = verify_pilot()
    if (
        historical["commit"] != state["pilot_commit"]
        or historical["run_id"] != state["pilot_run"]
    ):
        raise ValueError("Wrong pilot identity")
    inputs, noisy = _sources(state, design)
    identities = _identities(inputs, noisy)
    context = Evaluation(inputs.reference, inputs.labels, inputs.regions)
    for path in (EXPERIMENT_CONFIG, PERMISSION):
        snapshot = folder / path.name
        with snapshot.open("xb") as stream:
            stream.write(path.read_bytes())
        if brainweb.sha256(snapshot) != run["sha256"][f"configs/{path.name}"]:
            raise ValueError("Configuration snapshot mismatch")
    write_json(
        folder / "preflight.json",
        label=LABEL,
        run=run,
        input_checks=inputs.evidence,
        array_sha256=identities,
        pilot=historical,
        data_range=context.data_range,
    )
    original, shuffled = benchmark.order(design["matrix"])
    write_json(
        folder / "order.json",
        label=LABEL,
        original=original,
        shuffled=shuffled,
        preceding_controls=[row["U"] for row in design["matrix"].values()],
    )
    if _clean_commit() != run["commit"] or authorise() != (state, design):
        raise ValueError("Implementation or authorisation changed")
    results, timings, evidence, planes = _cells(
        folder, inputs, noisy, context, identities, shuffled, progress
    )
    progress.clear()
    progress.update(stage="summarise and verify reproduction")
    if [k for k, v in timings.items() if v is not None] != shuffled:
        raise ValueError("Unexpected realised benchmark order")
    summary = full_tables.summarise(folder, results, timings)
    write_json(
        folder / "comparisons.json",
        label=LABEL,
        controls=summary["controls"],
        strengths=summary["strengths"],
    )
    write_json(folder / "discordance.json", label=LABEL, **summary["discordance"])
    write_json(
        folder / "verification.json",
        label=LABEL,
        maximum_absolute_discrepancies=_maxima(evidence),
        cells=evidence,
    )
    reproduction = compare_pilot(folder)
    write_json(folder / "pilot_reproduction.json", label=LABEL, **reproduction)
    if not reproduction["passed"]:
        raise ValueError("Review recorded 5% reproduction discrepancies")
    progress.update(stage="inspection figures and final integrity")
    display = _figures(folder, planes)
    if (
        pilot_inputs.verify_sources() != inputs.evidence["source_sha256"]
        or _identities(inputs, noisy) != identities
        or verify_pilot() != historical
        or _clean_commit() != run["commit"]
        or authorise() != (state, design)
    ):
        raise ValueError("Inputs, pilot or implementation changed during execution")
    write_json(
        folder / "manifest.json",
        label=LABEL,
        **run,
        completed_utc=datetime.now(UTC).isoformat(),
        final_conditions=conditions(),
        status="technical checks passed",
        totals=summary["totals"],
        preflight="preflight.json",
        source_sha256=inputs.evidence["source_sha256"],
        data_range=context.data_range,
        execution_order=list(timings),
        cells=[f"cells/{key}.json" for key in results],
        benchmark_output=state["quality_output"],
        inputs_unchanged=True,
        pilot_reproduced=True,
        display=display,
        tables="tables.md",
    )
    seal(folder, label=LABEL)


def _figures(folder, planes):
    """Use one linear grayscale range from the 36 distinct comparison planes."""
    from .inspection import _show
    from .pilot_figures import DPI, HEADINGS, _grid

    images = folder / "figures"
    images.mkdir()
    lo = min(float(a.min()) for a in planes.values())
    hi = max(float(a.max()) for a in planes.values())
    paths = []
    for number, n in enumerate(NOISE, 1):
        headings = {
            k.replace("n05-", f"n{n:02d}-"): v.replace("5% noise", f"{n}% noise")
            for k, v in HEADINGS.items()
        }
        fig, axes = _grid(
            number,
            f"BrainWeb T1 at {n}% noise",
            "Axial z = 20 mm   ·   Native index 92   ·   "
            f"Shared grayscale ({lo:.3g} to {hi:.6g} native units)",
            headings=headings,
            label="MILESTONE 6   /   TECHNICAL INSPECTION",
        )
        for ax, key in zip(axes.flat, headings, strict=True):
            _show(ax, planes[key], 0, cmap="gray", vmin=lo, vmax=hi)
        path = images / f"n{n:02d}_z20.png"
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=DPI, metadata={"Description": LABEL})
        fig.clear()
        paths.append(path.relative_to(folder).as_posix())
    return {"index": 92, "z_mm": 20, "minimum": lo, "maximum": hi, "figures": paths}

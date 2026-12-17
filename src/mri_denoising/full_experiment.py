"""Explicit Milestone 6 entry point. Numerical imports follow thread setup."""

import argparse
import hashlib
import os
import platform
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import yaml

from . import pilot
from .config import PROJECT_ROOT
from .filter_config import EXPERIMENT_CONFIG, _UniqueLoader

PERMISSION = PROJECT_ROOT / "configs/full_experiment.yaml"
PERMISSION_SHA = "e5d5aff649bb1c636b57faad3415d51a1d3814b642290e9df65d004fe6c30e08"
OUTPUT = PROJECT_ROOT / "results/full_experiment"
LABEL = "Milestone 6 — BrainWeb full experiment"
NOISE = (1, 3, 5, 7, 9)
CODES = ("U", "G1", "G2", "M1", "M2", "N1", "N2")


def authorise(permission=PERMISSION, specification=EXPERIMENT_CONFIG):
    """Require both the separate authorisation and the exact historical design."""
    raw = permission.read_bytes()
    state = yaml.load(raw, Loader=_UniqueLoader)
    if (
        not isinstance(state, dict)
        or state.get("full_execution_authorised") is not True
        or hashlib.sha256(raw).hexdigest() != PERMISSION_SHA
    ):
        raise ValueError("Missing or altered Milestone 6 authorisation")
    design = pilot.authorise(specification)
    if (
        state["scientific_sha256"] != pilot.APPROVED["configs/experiment.yaml"]
        or design["dataset"]["reference_noise_percent"] != 0
        or tuple(design["matrix"]) != NOISE
        or any(
            tuple(row) != CODES
            or tuple(row.values()) != tuple(f"n{noise:02d}-{code}" for code in CODES)
            for noise, row in design["matrix"].items()
        )
    ):
        raise ValueError("Expected the unchanged 35-cell revision 2 design")
    return state, design


def conditions():
    """Sample load, supply and active power mode without changing system settings."""
    power = pilot._command("pmset", "-g", "batt").splitlines()
    settings = pilot._command("pmset", "-g").splitlines()
    mode = {
        line.split()[0]: line.split()[1]
        for line in settings
        if line.strip().startswith(("lowpowermode ", "powermode ", "highpowermode "))
    }
    return {
        "utc": datetime.now(UTC).isoformat(),
        "power": power[0],
        "battery": power[1].split(")")[-1].strip().split(";")[0]
        if len(power) > 1
        else "unreported",
        "power_mode": mode or "unreported",
        "load_average": os.getloadavg(),
    }


def _environment():
    details = pilot._environment()
    if (
        sys.platform != "darwin"
        or platform.machine() != "x86_64"
        or "i7-9750H" not in details["cpu"]
        or any(v != "1" for v in details["thread_limits"].values())
    ):
        raise RuntimeError("Use the approved Intel Mac and one numerical thread")
    details.pop("random_draws")
    details.update(
        benchmark=True,
        randomisation="one PCG64(42) shuffle only",
        conditions=conditions(),
        timer="time.perf_counter_ns",
        limitations="Thread limits requested. Background workloads and thermal "
        "conditions are not controlled. Supply and mode sampled around each cell.",
    )
    return details


def _storage(parent: Path) -> int:
    if parent.is_symlink() or parent.resolve() != parent:
        raise ValueError("Full-study outputs must stay under the local results tree")
    probe = "results/full_experiment/probe"
    if pilot._command("git", "check-ignore", probe) != probe or pilot._command(
        "git", "ls-files", "--", "results/full_experiment"
    ):
        raise ValueError("Full-study results must be ignored and untracked")
    free = shutil.disk_usage(parent.parent).free
    # Lossless uncompressed arrays plus 1 GiB for reports, figures and safety.
    if free < 30 * 7_109_137 * 8 + 2**30:
        raise OSError("Insufficient disk space for all outputs")
    return free


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["run-35"])
    parser.parse_args(argv)
    if "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ:
        raise RuntimeError("Tests cannot start a BrainWeb experiment")
    if any(name in sys.modules for name in ("numpy", "scipy", "skimage")):
        raise RuntimeError("Launch the dedicated command in a fresh interpreter")
    os.environ.update(dict.fromkeys(pilot.THREAD_LIMITS, "1"))
    os.environ["MPLBACKEND"] = "Agg"
    state, design = authorise()
    commit = pilot._clean_commit()
    if (
        Path.cwd().resolve() != PROJECT_ROOT
        or Path(pilot._command("git", "rev-parse", "--show-toplevel")) != PROJECT_ROOT
    ):
        raise RuntimeError("Run from the clean project root")
    environment = _environment()
    free = _storage(OUTPUT)
    start = datetime.now(UTC)
    identifier = f"full-{start:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder = pilot._reserve(OUTPUT, identifier)
    print(f"{LABEL}\n{identifier} at {commit}", flush=True)

    run = {
        "run_id": identifier,
        "commit": commit,
        "started_utc": start.isoformat(),
        "environment": environment,
        "disk_free_bytes": free,
        "sha256": {**pilot.APPROVED, "configs/full_experiment.yaml": PERMISSION_SHA},
        "command": "caffeinate -i uv run --locked python -m "
        "mri_denoising.full_experiment run-35",
    }
    _guarded_run(folder, run, state, design)
    print(f"Verified {folder.relative_to(PROJECT_ROOT)}", flush=True)


def _guarded_run(folder, run, state, design):
    """Preserve the identity, failing stage and completed outputs on exceptions."""
    from .full_run import execute
    from .pilot_outputs import write_json

    progress = {"stage": "software and Git checks"}
    try:
        pilot._command("git", "fsck", "--no-dangling")
        run["checks"] = pilot._software_checks()
        if pilot._clean_commit() != run["commit"]:
            raise RuntimeError("Code changed during preflight")
        _environment()
        authorise()
        execute(folder, run, progress, state, design)
    except BaseException as exc:
        write_json(
            folder / "failure.json",
            label=LABEL,
            run=run,
            progress=progress,
            exception=type(exc).__name__,
            message=str(exc),
        )
        raise


if __name__ == "__main__":
    main()

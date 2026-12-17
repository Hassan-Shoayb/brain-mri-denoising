"""Explicit, offline entry point for the restricted Milestone 5 pilot only."""

import argparse
import hashlib
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import distributions, version
from pathlib import Path
from uuid import uuid4

import yaml

from .config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from .filter_config import EXPERIMENT_CONFIG, _UniqueLoader, load_filters
from .metric_config import load_metric_config

LABEL = "PILOT — TECHNICAL VALIDATION ONLY"
CELLS = ("n05-U", "n05-G1", "n05-G2", "n05-M1", "n05-M2", "n05-N1", "n05-N2")
THREAD_LIMITS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)
# Pin complete files, including strengths, source identities and the seed.
# A changed specification requires explicit review, even when YAML is valid.
APPROVED = {
    "configs/experiment.yaml": (
        "1256be23e38ea6fe2ae93006b56fa9903e592b79d8873a93d18329335aba0a1e"
    ),
    "configs/default.yaml": (
        "404e9768d94c770a68404d2688aa9dc100671cadfcb97ab2fd6d49c05897d970"
    ),
    "configs/brainweb_sha256.json": (
        "895541de535281fdea226b113582f66b65e341491acab033622b18b2ae6bf9f5"
    ),
    "uv.lock": "721f6dc5cf27bfe09e77fa311184fc2207830a19110960a9366b588a802ca026",
}


def authorise(path: Path = EXPERIMENT_CONFIG) -> dict:
    """Require exactly the original 5% row and reject all other execution modes."""
    raw = path.read_bytes()
    design = yaml.load(raw, Loader=_UniqueLoader)
    protocol = design["protocol"]
    pilot = design["pilot"]
    if (
        protocol["execution_authorised"] is not False
        or protocol["authorised_scope"] != "controlled_5_percent_pilot_only"
        or pilot["authorised"] is not True
        or pilot["noise_percent"] != 5
        or pilot["reference_noise_percent"] != 0
        or tuple(pilot["cells"]) != CELLS
        or tuple(design["matrix"][5].values()) != CELLS
    ):
        raise ValueError("Only the seven authorised 5% pilot cells are permitted")
    if hashlib.sha256(raw).hexdigest() != APPROVED["configs/experiment.yaml"]:
        raise ValueError("Pilot configuration differs from the approved revision")
    load_metric_config(path)
    load_filters(path)
    return design


def _command(*args):
    return subprocess.check_output(args, cwd=PROJECT_ROOT, text=True).strip()


def _clean_commit() -> str:
    if _command("git", "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("A clean implementation commit is required")
    return _command("git", "rev-parse", "HEAD")


def _environment() -> dict:
    design = authorise()
    for relative, digest in APPROVED.items():
        if hashlib.sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected change to {relative}")
    if platform.python_version() != "3.11.15":
        raise ValueError("Use the approved Python 3.11.15 environment")
    for name, expected in design["protocol"]["software"].items():
        if version(name) != expected:
            raise ValueError(f"Unexpected {name} version")
    settings = load_config(DEFAULT_CONFIG)
    if settings.results != PROJECT_ROOT / "results" or settings.random_seed != 42:
        raise ValueError("Unexpected results directory or seed")
    if _command("git", "check-ignore", "results/pilot/probe") != "results/pilot/probe":
        raise ValueError("Pilot outputs must be ignored")
    if _command("git", "ls-files", "--", "results/pilot"):
        raise ValueError("Pilot outputs must be untracked")

    def hardware(field):
        return _command("sysctl", "-n", field)

    details = {
        "cpu": platform.processor(),
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "device": "CPU",
        "workers": 1,
        "thread_limits": {name: os.environ[name] for name in THREAD_LIMITS},
        "dependencies": {d.name: d.version for d in distributions()},
        "seed": settings.random_seed,
        "random_draws": 0,
        "benchmark": False,
        "load_average": os.getloadavg(),
    }
    if sys.platform == "darwin":
        details.update(
            cpu=hardware("machdep.cpu.brand_string"),
            physical_cores=int(hardware("hw.physicalcpu")),
            memory_bytes=int(hardware("hw.memsize")),
            power=_command("pmset", "-g", "batt").splitlines()[0],
            macos=platform.mac_ver()[0],
        )
    return details


def _software_checks():
    """Run both suites independently. The default suite never calls this runner."""
    checks = {}
    for args in (
        ("uv", "lock", "--check", "--offline"),
        ("uv", "pip", "check"),
        ("ruff", "check", "."),
        ("ruff", "format", "--check", "."),
        (sys.executable, "-m", "pytest", "-q"),
        (
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/verify_brainweb.py",
            "tests/verify_regions.py",
        ),
    ):
        name = " ".join(("python", *args[1:]) if args[0] == sys.executable else args)
        print(f"Checking {name}", flush=True)
        check = subprocess.run(args, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if check.returncode:
            raise RuntimeError(f"{name} failed\n{check.stdout}\n{check.stderr}")
        lines = (check.stdout or check.stderr).strip().splitlines()
        checks[name] = lines[-1] if lines else "passed"
    return checks


def _reserve(parent: Path, identifier: str) -> Path:
    if (
        parent.is_symlink()
        or Path(identifier).name != identifier
        or identifier in ("", "..")
    ):
        raise ValueError("Invalid pilot run path")
    folder = parent / identifier
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["run-5pct"])
    parser.parse_args(argv)
    if "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ:
        raise RuntimeError("Tests cannot launch a BrainWeb pilot")
    # Set these before importing NumPy, SciPy or any plotting library.
    os.environ.update(dict.fromkeys(THREAD_LIMITS, "1"))
    os.environ["MPLBACKEND"] = "Agg"
    commit = _clean_commit()
    environment = _environment()
    start = datetime.now(UTC)
    identifier = f"pilot-5pct-{start:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder = _reserve(PROJECT_ROOT / "results/pilot", identifier)
    print(f"{LABEL}\n{identifier} at {commit}", flush=True)

    from .pilot_inputs import load_inputs
    from .pilot_outputs import write_json
    from .pilot_run import execute

    progress = {"stage": "software preflight"}
    run = {
        "run_id": identifier,
        "commit": commit,
        "started_utc": start.isoformat(),
        "environment": environment,
        "sha256": APPROVED,
        "cell_order": CELLS,
        "command": "uv run --locked python -m mri_denoising.pilot run-5pct",
    }
    try:
        run["checks"] = _software_checks()
        if _clean_commit() != commit:
            raise RuntimeError("Implementation changed during preflight")
        _environment()
        progress["stage"] = "source and anatomical preflight"
        inputs = load_inputs()
        execute(folder, run, progress, inputs)
    except BaseException as exc:
        write_json(
            folder / "failure.json",
            run=run,
            progress=progress,
            exception=type(exc).__name__,
            message=str(exc),
        )
        raise
    print(f"Verified {folder.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()

"""Read-only provenance, geometry and anatomy checks for the 5% pilot."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import brainweb
from .anatomy import region_counts
from .config import PROJECT_ROOT, load_config
from .regions import MASK_NAMES, Regions, axial_index, build_regions, validate_regions
from .volumes import PUBLISHED_COUNTS, Volume, validate_grid

_ROLES = {"reference": 0, "noisy": 5, "labels": None}
_DIMENSIONS = ("zspace", "yspace", "xspace")


@dataclass(frozen=True)
class PilotInputs:
    """Only these three decoded arrays and the verified archive enter the pilot."""

    reference: np.ndarray
    noisy: np.ndarray
    labels: np.ndarray
    regions: Regions
    evidence: dict


def verify_sources() -> dict[str, str]:
    """Check all seven original files and fingerprint the provenance and archive."""
    settings = load_config()
    folder = settings.raw_data / "brainweb"
    paths = [
        PROJECT_ROOT / "configs" / "brainweb_sha256.json",
        folder / "manifest.json",
        settings.processed_data / "regions" / "regions.npz",
    ]
    hashes = {
        path.relative_to(PROJECT_ROOT).as_posix(): brainweb.sha256(path)
        for path in paths
    }
    for name, expected in brainweb.checksums().items():
        path = folder / name
        actual = brainweb.sha256(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        hashes[path.relative_to(PROJECT_ROOT).as_posix()] = actual
    return hashes


def _load_role(role: str, folder: Path, records: dict, hashes: dict) -> Volume:
    """Bind the fixed pilot role to the original verified file before decoding."""
    return load_source(_ROLES[role], folder, records, hashes)


def load_source(noise, folder: Path, records: dict, hashes: dict) -> Volume:
    """Bind a manifest entry to its verified path, digest and decoded volume."""
    name = brainweb.filename(noise)
    path = folder / name
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    record = records[name]
    if (
        record["noise_percent"] != noise
        or record["original_filename"] != name
        or record["local_filename"] != relative
        or record["local_sha256"] != hashes[relative]
    ):
        raise ValueError(f"Incorrect source assignment for {name}")
    # This loader independently checks every MINC plane's intensity scaling
    # and validates the expected affine, shape and discrete model counts.
    volume = brainweb.validate_file(path, noise, hashes[relative])
    if volume.dimensions != _DIMENSIONS:
        raise ValueError(f"Incorrect MINC dimension order for {name}")
    if noise is not None and (
        volume.data.dtype != np.float64 or not np.isfinite(volume.data).all()
    ):
        raise ValueError(f"Expected finite float64 data for {name}")
    volume.data.setflags(write=False)
    return volume


def _load_archive(path: Path, model: Volume) -> Regions:
    """Compare every stored array with the labels, without rewriting the archive."""
    keys = {*MASK_NAMES, "pairs", "affine", "dimensions"}
    with np.load(path, allow_pickle=False) as saved:
        if len(saved.files) != len(keys) or set(saved.files) != keys:
            raise ValueError("Unexpected or missing anatomical archive entries")
        if not np.array_equal(saved["dimensions"], model.dimensions):
            raise ValueError("Anatomical archive dimension order mismatch")
        if not np.array_equal(saved["affine"], model.affine):
            raise ValueError("Anatomical archive affine mismatch")
        regions = Regions(**{name: saved[name] for name in (*MASK_NAMES, "pairs")})

    # Independent four-direction reference check followed by a comparison
    # against the ordered reconstruction from the discrete model.
    validate_regions(model.data, regions)
    rebuilt = build_regions(model.data)
    for name in (*MASK_NAMES, "pairs"):
        array = getattr(regions, name)
        if not np.array_equal(array, getattr(rebuilt, name)):
            raise ValueError(f"Archived {name} differs from the reconstruction")
        array.setflags(write=False)
    return regions


def _check_totals(summary: dict) -> None:
    expected = {
        "gm": PUBLISHED_COUNTS[2],
        "wm": PUBLISHED_COUNTS[3],
        "combined": 1_577_689,
        "boundary": 353_769,
        "non_interface": 1_223_920,
        "pairs": 255_513,
    }
    if (
        any(summary["totals"][key] != value for key, value in expected.items())
        or summary["total_voxels"] != 7_109_137
        or summary["axial_slices"] != 181
        or summary["slices_with_region"]["boundary"] != 144
        or summary["slices_without_boundary"] != 37
    ):
        raise ValueError("Anatomical totals differ from the approved phantom")


def load_inputs() -> PilotInputs:
    """Verify the offline collection and return the three fixed pilot roles."""
    settings = load_config()
    hashes = verify_sources()
    # The existing verify stage checks the acquisition manifest against all
    # seven files offline. Only the three roles below are retained for use.
    records = brainweb.run("verify")
    folder = settings.raw_data / "brainweb"
    reference, noisy, model = (
        _load_role(role, folder, records, hashes)
        for role in ("reference", "noisy", "labels")
    )
    for volume in (noisy, model):
        validate_grid(
            volume.data.shape, volume.affine, reference.data.shape, reference.affine
        )
    indices = [
        axial_index(reference.affine, z, reference.data.shape[0]) for z in (-10, 20, 50)
    ]
    if indices != [62, 92, 122]:
        raise ValueError("Unexpected axial inspection positions")

    archive = settings.processed_data / "regions" / "regions.npz"
    regions = _load_archive(archive, model)
    summary, _ = region_counts(regions, model.affine)
    _check_totals(summary)
    evidence = {
        "source_sha256": hashes,
        "manifest_verified": True,
        "volumes": {
            role: records[brainweb.filename(noise)] for role, noise in _ROLES.items()
        },
        "minc_scaling_verified": True,
        "axial_axis": 0,
        "inspection_indices": indices,
        "anatomy": summary,
        "archive_matches_reconstruction": True,
    }
    return PilotInputs(reference.data, noisy.data, model.data, regions, evidence)

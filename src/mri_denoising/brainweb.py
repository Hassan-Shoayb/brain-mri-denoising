"""Acquire only the approved precomputed BrainWeb volumes and verify them offline."""

import argparse
import hashlib
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

from .config import PROJECT_ROOT, load_config
from .inspection import make_figures
from .volumes import (
    EXPECTED_AFFINE,
    EXPECTED_SHAPE,
    MAX_BYTES,
    Volume,
    check_anatomy,
    load_minc,
    validate_grid,
)

BASE = "https://brainweb.bic.mni.mcgill.ca"
ENDPOINT = BASE + "/cgi/brainweb1"
PILOT = (0, 5, None)  # None identifies the discrete anatomical model.
REMAINING = (1, 3, 7, 9)


def alias(noise: int | None) -> str:
    if noise is None:
        return "phantom_1.0mm_normal_crisp"
    if noise not in PILOT + REMAINING:
        raise ValueError("Unapproved BrainWeb noise level")
    return f"T1 ICBM normal 1mm pn{noise} rf0"


def filename(noise: int | None) -> str:
    """Use the descriptive filename provided in the official response."""
    return alias(noise).lower().replace(" ", "_") + ".mnc.gz"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(noise: int | None) -> bytes:
    """Submit BrainWeb's MINC download form with optional personal fields blank."""
    form = {
        "do_download_alias": alias(noise),
        "format_value": "minc",
        "zip_value": "gnuzip",
        "who_name": "",
        "who_institution": "",
        "who_email": "",
        "download_for_real": "[Start download!]",
    }
    with urlopen(ENDPOINT, urlencode(form).encode(), timeout=180) as response:
        if response.status != 200 or response.geturl() != ENDPOINT:
            raise ValueError("Unexpected BrainWeb response")
        if response.headers.get_filename() != filename(noise):
            raise ValueError("Unexpected filename. Check the BrainWeb form.")
        if response.headers.get_content_type() != "application/octet-stream":
            raise ValueError("Expected binary BrainWeb content")
        payload = response.read(MAX_BYTES + 1)
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != len(payload):
            raise ValueError("Incomplete BrainWeb response")
        if len(payload) > MAX_BYTES or not payload.startswith(b"\x1f\x8b"):
            raise ValueError("Expected a gzip archive within the volume size limit")
    return payload


def checksums() -> dict[str, str]:
    """The local December 2026 baseline, not a publisher signature."""
    path = PROJECT_ROOT / "configs" / "brainweb_sha256.json"
    hashes = json.loads(path.read_text(encoding="utf-8"))
    if set(hashes) != {filename(n) for n in PILOT + REMAINING}:
        raise ValueError("Checksum list differs from the approved collection")
    return hashes


def validate_file(path: Path, noise: int | None, digest: str) -> Volume:
    """Reject changed bytes before parsing, then check the published physical grid."""
    if sha256(path) != digest:
        raise ValueError(
            f"SHA-256 mismatch for {filename(noise)}. Investigate before use."
        )
    volume = load_minc(path, labels=noise is None)
    validate_grid(volume.data.shape, volume.affine, EXPECTED_SHAPE, EXPECTED_AFFINE)
    if noise is None:
        check_anatomy(volume)
    return volume


def acquire(path: Path, noise: int | None, digest: str) -> Volume:
    """Verify a temporary archive before adding it without overwriting a raw file."""
    with NamedTemporaryFile(dir=path.parent, suffix=".part") as temp:
        temp.write(fetch(noise))
        temp.flush()
        candidate = Path(temp.name)
        volume = validate_file(candidate, noise, digest)
        path.hardlink_to(candidate)
    return volume


def describe_file(
    path: Path, noise: int | None, volume: Volume, retrieved: date
) -> dict:
    """Record public identifiers, the original compressed bytes and decoded metadata."""
    model = noise is None
    source = "/brainweb/anatomic_normal.html" if model else "/selection_normal.html"
    record = {
        "dataset_identifier": alias(noise),
        "phantom": "BrainWeb original normal",
        "original_filename": filename(noise),
        "local_filename": path.relative_to(PROJECT_ROOT).as_posix(),
        "official_source": BASE + source,
        "retrieval_date_utc": retrieved.isoformat(),
        "sequence": None if model else "T1-weighted magnitude",
        "protocol": None if model else "ICBM",
        "noise_percent": noise,
        "intensity_non_uniformity_percent": None if model else 0,
        "slice_thickness_mm": None if model else 1,
        "file_format": "MINC 1",
        "compression": "gzip",
        "file_size_bytes": path.stat().st_size,
        "local_sha256": sha256(path),
        "publisher_sha256": None,
        **volume.describe(),
        "validation_status": "passed",
    }
    if model:
        record["tissues"] = check_anatomy(volume)
    return record


def write_manifest(path: Path, records: dict) -> None:
    text = json.dumps(records, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as temp:
        temp.write(text)
    Path(temp.name).replace(path)


def run(stage: str) -> dict:
    """Do not fetch any follow-up image until the entire pilot has passed again."""
    settings = load_config()
    folder = settings.raw_data / "brainweb"
    manifest = folder / "manifest.json"
    baseline = checksums()
    records = (
        json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    )
    if stage == "pilot":
        folder.mkdir(parents=True, exist_ok=True)
        requested, allowed = PILOT, PILOT
    elif stage == "complete":
        requested, allowed = PILOT + REMAINING, REMAINING
    elif stage == "verify":
        requested, allowed = PILOT + REMAINING, ()
    else:
        raise ValueError("Unknown stage")
    if set(records) - set(baseline):
        raise ValueError("Unexpected entry in BrainWeb manifest")

    volumes = {}
    for noise in requested:
        name = filename(noise)
        path = folder / name
        if path.exists():
            volume = validate_file(path, noise, baseline[name])
            if name not in records:
                raise ValueError(
                    f"Missing provenance for {name}. Restore the manifest."
                )
            previous = records[name]
            retrieved = date.fromisoformat(previous["retrieval_date_utc"])
            current = describe_file(path, noise, volume, retrieved)
            # Floating-point reductions can differ in the last bits across CPUs.
            for key in ("mean", "std"):
                if math.isclose(current[key], previous[key], rel_tol=1e-12):
                    current[key] = previous[key]
            if current != previous:
                raise ValueError(f"Manifest mismatch for {name}. Review the metadata.")
        elif noise in allowed and name not in records:
            volume = acquire(path, noise, baseline[name])
            retrieved = datetime.now(UTC).date()
            records[name] = describe_file(path, noise, volume, retrieved)
            write_manifest(manifest, records)
        else:
            raise FileNotFoundError(f"Missing {name}. Check the pilot and local files.")
        if volumes:
            reference = volumes[0]
            validate_grid(
                volume.data.shape, volume.affine, reference.data.shape, reference.affine
            )
        volumes[noise] = volume
        print(f"Validated {name}")
    if stage != "verify":
        make_figures(
            {n: v.data for n, v in volumes.items() if n is not None},
            volumes[None].data,
            volumes[0].affine,
            settings.results / "figures" / "brainweb",
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("pilot", "complete", "verify"),
        help="Run pilot first. Review the overlays before complete. "
        "Verify is offline and read-only.",
    )
    run(parser.parse_args().stage)


if __name__ == "__main__":
    main()

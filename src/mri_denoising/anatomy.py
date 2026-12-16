"""Reproduce Milestone 3A offline from the approved BrainWeb collection."""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from . import brainweb
from .config import load_config
from .region_figures import make_figures
from .regions import (
    Regions,
    axial_coordinates,
    build_regions,
    validate_regions,
)
from .volumes import PUBLISHED_COUNTS, Volume, validate_grid


def load_inputs() -> tuple[Volume, Volume]:
    """Verify the full local collection, then read only the reference and labels."""
    folder = load_config().raw_data / "brainweb"
    hashes = brainweb.checksums()
    for name, expected in hashes.items():
        if brainweb.sha256(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    volumes = []
    for noise in (0, None):
        name = brainweb.filename(noise)
        volume = brainweb.validate_file(folder / name, noise, hashes[name])
        if volume.dimensions != ("zspace", "yspace", "xspace"):
            raise ValueError("Unexpected MINC dimension order")
        axial_coordinates(volume.affine, volume.data.shape[0])
        volume.data.setflags(write=False)
        volumes.append(volume)
    reference, model = volumes
    validate_grid(
        model.data.shape, model.affine, reference.data.shape, reference.affine
    )
    return reference, model


def region_counts(regions: Regions, affine: np.ndarray) -> tuple[dict, list[dict]]:
    """Count masks and pairs separately, including every plane with zero contacts."""
    depth, height, width = regions.gm.shape
    z_mm = axial_coordinates(affine, depth)
    counts = {name: mask.sum(axis=(1, 2)) for name, mask in regions.masks().items()}
    counts["pairs"] = np.bincount(regions.pairs[:, 0, 0], minlength=depth)
    per_slice = [
        {
            "slice_index": index,
            "z_mm": float(z_mm[index]),
            "total_voxels": height * width,
            **{name: int(values[index]) for name, values in counts.items()},
        }
        for index in range(depth)
    ]
    totals = {name: int(values.sum()) for name, values in counts.items()}
    occupied = {name: int(np.count_nonzero(values)) for name, values in counts.items()}
    summary = {
        "shape_zyx": list(regions.gm.shape),
        "orientation": list(nib.aff2axcodes(affine)),
        "total_voxels": regions.gm.size,
        "totals": totals,
        "boundary_percent_of_combined": (
            100 * totals["boundary"] / totals["combined"]
            if totals["combined"]
            else None
        ),
        "axial_slices": depth,
        "slices_with_region": occupied,
        "slices_without_boundary": depth - occupied["boundary"],
    }
    return summary, per_slice


def evaluate_anatomy(model: Volume) -> tuple[Regions, dict, list[dict]]:
    """Validate the definition and the approved tissue totals before saving files."""
    regions = build_regions(model.data)
    validate_regions(model.data, regions)
    summary, rows = region_counts(regions, model.affine)
    totals = summary["totals"]
    if (totals["gm"], totals["wm"]) != PUBLISHED_COUNTS[2:4]:
        raise ValueError("Tissue counts differ from the approved anatomical model")
    if totals["combined"] != 1_577_689 or (
        totals["boundary"] + totals["non_interface"] != totals["combined"]
    ):
        raise ValueError("Inconsistent combined tissue count")
    return regions, summary, rows


def save_regions(folder: Path, regions: Regions, model: Volume) -> None:
    """Keep pair indices, native geometry and all Boolean masks in the same archive."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "regions.npz",
        **regions.masks(),
        pairs=regions.pairs,
        affine=model.affine,
        dimensions=np.asarray(model.dimensions),
    )


def save_counts(folder: Path, summary: dict, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (folder / "slices.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    settings = load_config()
    reference, model = load_inputs()
    regions, summary, rows = evaluate_anatomy(model)
    save_regions(settings.processed_data / "regions", regions, model)
    save_counts(settings.results / "tables" / "regions", summary, rows)
    make_figures(
        reference.data,
        model.data,
        model.affine,
        regions,
        settings.results / "figures" / "regions",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

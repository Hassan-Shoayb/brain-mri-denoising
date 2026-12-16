"""Local BrainWeb quality-control figures for volumes on a validated common grid."""

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from nibabel.affines import apply_affine
from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation

from .volumes import EXPECTED_SHAPE, TISSUES

# The three views intersect at this point in the original phantom's world space.
POINT_MM = (0, -18, 20)
VIEWS = (
    f"Axial   ·   z = {POINT_MM[2]} mm",
    f"Coronal   ·   y = {POINT_MM[1]} mm",
    f"Sagittal   ·   x = {POINT_MM[0]} mm",
)
NOISE_LEVELS = (0, 1, 3, 5, 7, 9)
COLOURS = (
    "#000000",
    "#486BCC",
    "#28C9CE",
    "#FFAD38",
    "#BD4987",
    "#874B40",
    "#FA9C8B",
    "#E2E5EC",
    "#AC7BEA",
    "#639555",
)
INK = "#162C43"


def extract_views(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return axial, coronal and sagittal slices for display with lower origin."""
    if data.ndim != 3:
        raise ValueError("Inspection requires a 3D volume")
    # NiBabel's orientation maps each native axis to a signed RAS+ axis.
    # Transpose and reverse axes as views only, without resampling voxels.
    orientation = io_orientation(affine)
    ras = apply_orientation(data, orientation)
    ras_affine = affine @ inv_ornt_aff(orientation, data.shape)
    if not np.allclose(ras_affine[:3, :3], np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("Inspection requires an axis-aligned 1 mm grid")
    indices = apply_affine(np.linalg.inv(ras_affine), POINT_MM)
    xyz = np.rint(indices).astype(int)
    if not np.allclose(indices, xyz, atol=1e-6, rtol=0):
        raise ValueError("Requested point does not fall on a voxel centre")
    if (xyz < 0).any() or (xyz >= ras.shape).any():
        raise ValueError("Requested point is outside the volume")
    x, y, z = xyz
    return ras[:, :, z].T, ras[:, y, :].T, ras[x, :, :].T


def _panels(title, subtitle, headings, legend_height=0):
    """Create equally scaled, square image panels with room for a tissue key."""
    n = len(headings)
    width = {2: 9, 3: 11.4, 6: 17.4}[n]
    height = width / n + 1.3 + legend_height
    fig = Figure(figsize=(width, height), facecolor="white")
    fig.text(0.025, 1 - 0.38 / height, title, size=17, weight="bold", color=INK)
    fig.text(0.025, 1 - 0.67 / height, subtitle, size=10.5, color="#44596D")
    axes = fig.subplots(1, n)
    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        wspace=0.045,
        bottom=(0.15 + legend_height) / height,
        top=1 - 1.18 / height,
    )
    for ax, heading in zip(axes, headings, strict=True):
        ax.set_title(heading, size=11, weight="bold", color=INK, pad=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig, axes


def _show(ax, image, plane, **kwargs):
    """Show the complete field of view and label all four anatomical directions."""
    ax.imshow(image, origin="lower", interpolation="none", **kwargs)
    rows, cols = image.shape
    half = max(EXPECTED_SHAPE) / 2 + 17  # Common scale and space for directions.
    ax.set_xlim((cols - 1) / 2 - half, (cols - 1) / 2 + half)
    ax.set_ylim((rows - 1) / 2 - half, (rows - 1) / 2 + half)
    positions = ((0.04, 0.5), (0.96, 0.5), (0.5, 0.04), (0.5, 0.96))
    directions = ("LRPA", "LRIS", "PAIS")[plane]
    for (x, y), letter in zip(positions, directions, strict=True):
        ax.text(
            x,
            y,
            letter,
            transform=ax.transAxes,
            ha="center",
            va="center",
            size=9,
            weight="bold",
            color="white",
        )


def _histograms(mris, limits, output_dir):
    fig = Figure(figsize=(9, 5), layout="constrained", facecolor="white")
    ax = fig.subplots()
    edges = np.linspace(*limits, 129)
    for noise, colour in [(0, "#17668A"), (5, "#C9541A")]:
        counts, _ = np.histogram(mris[noise], bins=edges)
        ax.stairs(
            counts,
            edges,
            baseline=None,
            color=colour,
            linewidth=1.7,
            label=f"{noise}% noise",
        )
    ax.set(
        yscale="log",
        xlim=limits,
        xlabel="Scaled MINC intensity",
        ylabel="Voxel count (log scale)",
    )
    ax.set_title(
        "BrainWeb T1 intensity distributions",
        loc="left",
        color=INK,
        weight="bold",
        size=16,
        pad=27,
    )
    ax.text(
        0,
        1.025,
        "Whole volumes including background   ·   128 shared bins",
        transform=ax.transAxes,
        color="#44596D",
        size=10,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE3EA")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output_dir / "05_histograms.png", dpi=150)


def make_figures(
    mris: dict[int, np.ndarray],
    labels: np.ndarray,
    affine: np.ndarray,
    output_dir: Path,
) -> None:
    """Draw the pilot figures and add the six-panel series for a complete set."""
    if set(mris) not in ({0, 5}, set(NOISE_LEVELS)):
        raise ValueError("Expected the pilot pair or all six approved noise levels")
    if any(volume.shape != labels.shape for volume in mris.values()):
        raise ValueError("Inspection requires matching shapes")
    output_dir.mkdir(parents=True, exist_ok=True)
    images = {noise: extract_views(data, affine) for noise, data in mris.items()}
    tissues = extract_views(labels, affine)
    lo = min(mris[n].min() for n in (0, 5))
    hi = max(mris[n].max() for n in (0, 5))
    window = f"Shared MINC intensity range {lo:.5g} to {hi:.5g}"
    grey = dict(cmap="gray", vmin=lo, vmax=hi)
    palette = dict(cmap=ListedColormap(COLOURS), vmin=-0.5, vmax=9.5)

    fig, axes = _panels(
        "BrainWeb T1 reference", f"0% noise   ·   RF 0%   ·   {window}", VIEWS
    )
    for plane, ax in enumerate(axes):
        _show(ax, images[0][plane], plane, **grey)
    fig.savefig(output_dir / "01_reference.png", dpi=150)

    fig, axes = _panels(
        "BrainWeb T1 pilot pair", f"{VIEWS[0]}   ·   {window}", ["0% noise", "5% noise"]
    )
    for ax, noise in zip(axes, (0, 5), strict=True):
        _show(ax, images[noise][0], 0, **grey)
    fig.savefig(output_dir / "02_noise_pair.png", dpi=150)

    fig, axes = _panels(
        "Discrete anatomical model",
        "BrainWeb normal phantom   ·   One tissue label per voxel",
        VIEWS,
        legend_height=0.8,
    )
    for plane, ax in enumerate(axes):
        _show(ax, tissues[plane], plane, **palette)
    handles = [
        Patch(color=COLOURS[i], label=f"{i}  {tissue}")
        for i, tissue in enumerate(TISSUES)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=5,
        frameon=False,
        handlelength=1.2,
        borderaxespad=1,
    )
    fig.savefig(output_dir / "03_labels.png", dpi=150)

    fig, axes = _panels(
        "Grey and white matter on the T1 reference",
        "0% noise   ·   Discrete labels at 50% opacity",
        VIEWS,
        legend_height=0.45,
    )
    for plane, ax in enumerate(axes):
        _show(ax, images[0][plane], plane, **grey)
        layer = tissues[plane]
        ax.imshow(
            layer,
            origin="lower",
            interpolation="none",
            alpha=0.5 * np.isin(layer, (2, 3)),
            **palette,
        )
    fig.legend(
        handles=handles[2:4],
        loc="lower center",
        ncols=2,
        frameon=False,
        borderaxespad=0.8,
    )
    fig.savefig(output_dir / "04_overlay.png", dpi=150)

    _histograms(mris, (lo, hi), output_dir)
    if len(mris) == len(NOISE_LEVELS):
        lo = min(data.min() for data in mris.values())
        hi = max(data.max() for data in mris.values())
        fig, axes = _panels(
            "BrainWeb T1 noise series",
            f"{VIEWS[0]} · RF 0% · Shared MINC intensity range {lo:.5g} to {hi:.5g}",
            [f"{noise}% noise" for noise in NOISE_LEVELS],
        )
        for ax, noise in zip(axes, NOISE_LEVELS, strict=True):
            _show(ax, images[noise][0], 0, cmap="gray", vmin=lo, vmax=hi)
        fig.savefig(output_dir / "06_noise_series.png", dpi=150)

"""Local anatomical inspection on the verified native BrainWeb axial grid."""

from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import StrMethodFormatter
from nibabel.affines import apply_affine

from .inspection import COLOURS, INK, _panels, _show
from .regions import Regions, axial_coordinates, axial_index

PLANES_MM = (-10, 20, 50)
GM, WM = COLOURS[2:4]
BOUNDARY = "#FF4C92"
COMBINED = "#B5D8FF"
OTHER = "#83DFBD"
MUTED = "#44596D"
DPI = 240


def _mask_row(title, items, path):
    """Use the same physical window for all three binary masks."""
    headings = [f"{name}   ·   {mask.sum():,}" for name, mask, _ in items]
    fig, axes = _panels(
        title, "Axial z = 20 mm   ·   Voxel counts on this slice", headings
    )
    for ax, (_, mask, colour) in zip(axes, items, strict=True):
        _show(ax, mask, 0, cmap=ListedColormap(["black", colour]), vmin=0, vmax=1)
    fig.savefig(path, dpi=DPI)


def _overlay(ax, reference, boundary, window):
    _show(ax, reference, 0, **window)
    ax.imshow(
        boundary,
        origin="lower",
        interpolation="none",
        alpha=0.75,
        cmap=ListedColormap(["none", BOUNDARY]),
        vmin=0,
        vmax=1,
    )


def _single(title, subtitle):
    fig = Figure(figsize=(6, 6.9), facecolor="white")
    fig.text(0.04, 0.94, title, size=17, color=INK, weight="bold")
    fig.text(0.04, 0.896, subtitle, size=10.5, color=MUTED)
    ax = fig.add_axes([0.04, 0.07, 0.92, 0.80])
    ax.set(xticks=[], yticks=[], facecolor="black")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.legend(
        handles=[Patch(color=BOUNDARY, label="Grey–white matter boundary")],
        loc="lower center",
        frameon=False,
        handlelength=1.3,
        borderaxespad=0.75,
    )
    return fig, ax


def _detail_grid(ax, image, palette):
    """One square per original voxel, without smoothing or resampling."""
    size = len(image)
    _show(ax, image, 0, cmap=palette, vmin=0, vmax=palette.N - 1)
    edges = np.arange(size + 1) - 0.5
    ax.vlines(edges, -0.5, size - 0.5, colors=INK, linewidth=0.5)
    ax.hlines(edges, -0.5, size - 0.5, colors=INK, linewidth=0.5)
    ax.set(xlim=(-1.5, size + 0.5), ylim=(-1.5, size + 0.5))


def _detail(reference, labels, regions, affine, index, window, path):
    """Show a fixed 10 × 10 crop of the full-slice masks and stored pair list."""
    # Inclusive voxel centres x = 43…52 mm, y = −57…−48 mm, z = 20 mm.
    centre = apply_affine(np.linalg.inv(affine), [43, -57, 20])
    if not np.allclose(centre, np.rint(centre), rtol=0, atol=1e-6):
        raise ValueError("The inspection crop is off the voxel grid")
    _, y, x = np.rint(centre).astype(int)
    width = 10
    area = np.s_[index, y : y + width, x : x + width]
    tile = labels[area]
    mask = regions.boundary[area]
    pairs = regions.pairs
    # Translate (z, y, x) to panel coordinates (x, y). Keep entire pairs only.
    plane = pairs[pairs[:, 0, 0] == index]
    local = plane[:, :, [2, 1]] - [x, y]
    links = local[((local >= 0) & (local < width)).all(axis=(1, 2))]
    fig, axes = _panels(
        "How adjacent voxels form the boundary",
        "Axial z = 20 mm   ·   Voxel centres x = 43 to 52 mm, y = −57 to −48 mm",
        [
            "Location on the T1 reference",
            "Discrete labels   ·   10 × 10 voxels",
            f"{len(links)} pairs   ·   {mask.sum()} unique endpoints",
        ],
        legend_height=0.45,
    )
    _show(axes[0], reference[index], 0, **window)
    axes[0].add_patch(
        Rectangle(
            (x - 0.5, y - 0.5),
            width,
            width,
            edgecolor=BOUNDARY,
            linewidth=1.6,
            fill=False,
        )
    )
    _detail_grid(axes[1], tile, ListedColormap(COLOURS))
    for row, col in np.ndindex(tile.shape):
        axes[1].text(
            col,
            row,
            str(tile[row, col]),
            color=INK,
            ha="center",
            va="center",
            weight="bold",
            size=10,
        )
    _detail_grid(axes[2], mask, ListedColormap(["#33465A", BOUNDARY]))
    axes[2].add_collection(LineCollection(links, colors=INK, linewidths=1.8))
    rows, cols = np.nonzero(mask)
    axes[2].scatter(cols, rows, s=17, color=INK, zorder=3)
    fig.legend(
        handles=[
            Patch(color=GM, label="2   Grey matter"),
            Patch(color=WM, label="3   White matter"),
            Patch(color=BOUNDARY, label="Boundary voxel"),
            Line2D([], [], color=INK, marker="o", markersize=4, label="Adjacent pair"),
        ],
        loc="lower center",
        ncols=4,
        frameon=False,
        borderaxespad=0.85,
    )
    fig.savefig(path, dpi=DPI)


def _coverage(regions, affine, path):
    """Plot all axial slices, including zero counts, on a common count axis."""
    z = axial_coordinates(affine, len(regions.combined))
    fig = Figure(figsize=(10.5, 5.1), facecolor="white")
    ax = fig.add_axes([0.105, 0.14, 0.86, 0.65])
    fig.text(
        0.035,
        0.91,
        "Tissue coverage across axial slices",
        color=INK,
        weight="bold",
        size=17,
    )
    fig.text(
        0.035,
        0.85,
        f"All {len(z)} slices   ·   Dashed lines mark the three inspection planes",
        color=MUTED,
        size=10.5,
    )
    for mask, colour, label in [
        (regions.combined, "#17668A", "Combined tissue"),
        (regions.boundary, "#D0296C", "Boundary"),
    ]:
        ax.plot(z, mask.sum(axis=(1, 2)), color=colour, linewidth=2, label=label)
    for plane in PLANES_MM:
        ax.axvline(plane, color="#91A1B4", linestyle="--", linewidth=0.9, zorder=0)
    ax.set(
        xlabel="Axial coordinate z (mm)",
        ylabel="Voxels per slice",
        xlim=(z[0], z[-1]),
        xticks=[z[0], -50, -30, *PLANES_MM, 70, 90, z[-1]],
    )
    ax.margins(y=0.035)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE3EA")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper right", facecolor="white", edgecolor="none", framealpha=1)
    fig.savefig(path, dpi=DPI)


def make_figures(
    reference: np.ndarray,
    labels: np.ndarray,
    affine: np.ndarray,
    regions: Regions,
    output_dir: Path,
) -> None:
    """Render the seven inspection figures from validated, unmodified inputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    indices = [axial_index(affine, z, len(reference)) for z in PLANES_MM]
    i = indices[1]
    window = dict(cmap="gray", vmin=reference.min(), vmax=reference.max())
    boundary = regions.boundary[i]
    combined = ("Combined tissue", regions.combined[i], COMBINED)
    _mask_row(
        "Grey and white matter masks",
        [
            ("Grey matter", regions.gm[i], GM),
            ("White matter", regions.wm[i], WM),
            combined,
        ],
        output_dir / "01_tissue.png",
    )

    n_pairs = np.count_nonzero(regions.pairs[:, 0, 0] == i)
    fig, ax = _single(
        "Grey–white matter boundary",
        f"Axial z = 20 mm   ·   {boundary.sum():,} voxels   ·   {n_pairs:,} pairs",
    )
    _show(ax, boundary, 0, cmap=ListedColormap(["black", BOUNDARY]), vmin=0, vmax=1)
    fig.savefig(output_dir / "02_boundary.png", dpi=DPI)

    fig, ax = _single(
        "Boundary on the T1 reference", "Axial z = 20 mm   ·   0% noise   ·   RF 0%"
    )
    _overlay(ax, reference[i], boundary, window)
    fig.savefig(output_dir / "03_overlay.png", dpi=DPI)

    _mask_row(
        "Combined tissue split by boundary membership",
        [
            combined,
            ("Boundary", boundary, BOUNDARY),
            ("Non-interface tissue", regions.non_interface[i], OTHER),
        ],
        output_dir / "04_partition.png",
    )
    _detail(reference, labels, regions, affine, i, window, output_dir / "05_detail.png")
    _coverage(regions, affine, output_dir / "06_counts.png")

    fig, axes = _panels(
        "Grey–white matter boundary at three axial levels",
        "T1 reference   ·   0% noise   ·   RF 0%   ·   Shared intensity range",
        [
            f"z = {z} mm   ·   Slice index {idx}"
            for z, idx in zip(PLANES_MM, indices, strict=True)
        ],
        legend_height=0.45,
    )
    for ax, idx in zip(axes, indices, strict=True):
        _overlay(ax, reference[idx], regions.boundary[idx], window)
    fig.legend(
        handles=[Patch(color=BOUNDARY, label="Grey–white matter boundary")],
        loc="lower center",
        frameon=False,
        borderaxespad=0.8,
    )
    fig.savefig(output_dir / "07_slices.png", dpi=DPI)

"""Local inspection figures for the restricted 5% pilot on the native SAR grid."""

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .inspection import INK, _show
from .pilot import LABEL
from .region_figures import BOUNDARY, DPI, MUTED, PLANES_MM, _overlay
from .regions import Regions
from .volumes import EXPECTED_SHAPE

INDICES = (62, 92, 122)
# The reviewed 10 × 10 patch plus 25 voxels on each side.
CROP = np.s_[44:104, 108:168]
HEADINGS = {
    "reference": "T1 reference  ·  0% noise",
    "n05-U": "Unfiltered  ·  5% noise",
    "n05-G1": "Gaussian  ·  σ = 0.5",
    "n05-G2": "Gaussian  ·  σ = 1.0",
    "n05-M1": "Median  ·  3 × 3",
    "n05-M2": "Median  ·  5 × 5",
    "n05-N1": "Fast NLM  ·  h = 20",
    "n05-N2": "Fast NLM  ·  h = 40",
}
FILES = (
    "figure_1_comparison.png",
    "figure_2_absolute_error.png",
    "figure_3_detail.png",
    "figure_4_fixed_boundary.png",
    "figure_5_contrast_error.png",
    "figure_6_axial_levels.png",
)


def _contact_map(reference, evaluated, pairs):
    """Average incident absolute contact errors at each endpoint for display."""
    g, w = tuple(pairs[:, 0].T), tuple(pairs[:, 1].T)
    errors = np.abs((evaluated[w] - evaluated[g]) - (reference[w] - reference[g]))
    sums = np.zeros_like(reference)
    counts = np.zeros(reference.shape, dtype=np.int32)
    for endpoint in (g, w):
        np.add.at(sums, endpoint, errors)
        np.add.at(counts, endpoint, 1)
    np.divide(sums, counts, out=sums, where=counts != 0)
    return np.ma.masked_array(sums, mask=counts == 0)


def _grid(number, title, subtitle, *, colour_bar=False, headings=HEADINGS, label=LABEL):
    """Lay out square panels at a common physical scale with a reserved header."""
    multi = number == 6
    rows, cols = (3, 8) if multi else (2, 4)
    side = 2.15 if multi else 3.35
    left = 1.38 if multi else 0.32
    gap = 0.09
    row_gap = gap if multi else 0.5
    bottom = 1.02 if colour_bar else 0.58 if number == 4 else 0.26
    width = left + cols * side + (cols - 1) * gap + 0.32
    height = (1.52 if multi else 1.31) + rows * side + (rows - 1) * row_gap + bottom
    fig = Figure(figsize=(width, height), facecolor="white")
    fig.text(
        0.32 / width,
        1 - 0.42 / height,
        f"{number}   {title}",
        color=INK,
        size=18,
        weight="bold",
    )
    fig.text(
        1 - 0.32 / width,
        1 - 0.40 / height,
        label,
        color="#17668A",
        size=11,
        weight="bold",
        ha="right",
    )
    fig.text(0.32 / width, 1 - 0.74 / height, subtitle, color=MUTED, size=11)
    axes = fig.subplots(rows, cols)
    fig.subplots_adjust(
        left=left / width,
        right=1 - 0.32 / width,
        bottom=bottom / height,
        top=1 - (1.52 if multi else 1.31) / height,
        wspace=gap / side,
        hspace=row_gap / side,
    )
    for i, ax in enumerate(axes.flat):
        ax.set(xticks=[], yticks=[], facecolor="black")
        ax.spines[:].set_visible(False)
        if not multi or i < cols:
            key = list(headings)[i]
            caption = headings[key]
            if key != "reference":
                caption = key + ("\n" if multi else "   ·   ") + caption
            elif multi:
                caption = "T1 reference\n0% noise"
            ax.set_title(
                caption, color=INK, size=10 if multi else 11, weight="bold", pad=8
            )
    return fig, axes


def _save(fig, folder, number):
    with (folder / FILES[number - 1]).open("xb") as stream:
        fig.savefig(stream, format="png", dpi=DPI, metadata={"Description": LABEL})
    fig.clear()


def _error_figure(folder, number, title, subtitle, reference, window, maps):
    """Use the greyscale reference for context and one scale for all seven maps."""
    fig, axes = _grid(number, title, subtitle, colour_bar=True)
    _show(axes[0, 0], reference, 0, **window)
    upper = float(max(values.max() for values in maps)) or 1.0
    # Keep zero distinguishable from black pixels without a contact.
    cmap = ListedColormap(colormaps["inferno"](np.linspace(0.18, 1, 256)))
    for ax, values in zip(axes.flat[1:], maps, strict=True):
        _show(ax, values, 0, cmap=cmap, vmin=0, vmax=upper)
    bar = fig.colorbar(
        axes[-1, -1].images[0],
        cax=fig.add_axes([0.25, 0.078, 0.50, 0.017]),
        orientation="horizontal",
        ticks=np.linspace(0, upper, 6),
        format="%.4g",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK, labelsize=10)
    bar.set_label("Absolute error in native intensity units", color=INK, size=10)
    _save(fig, folder, number)
    return [0.0, upper]


def make_figures(folder: Path, planes: dict[str, np.ndarray], regions: Regions) -> dict:
    """Render only the three preselected planes, ordered by increasing world z.

    The caller verifies the native affine and region archive before extracting
    the planes. No figure selection or scaling depends on evaluation scores.
    """
    if set(planes) != set(HEADINGS) or any(
        a.shape != (3, *EXPECTED_SHAPE[1:])
        or a.dtype != np.float64
        or not np.isfinite(a).all()
        for a in planes.values()
    ):
        raise ValueError("Expected three finite float64 views for each pilot image")
    if any((folder / name).exists() for name in FILES):
        raise FileExistsError("Pilot inspection figures already exist")

    index = INDICES[1]
    boundary = regions.boundary[index]
    pairs = regions.pairs[regions.pairs[:, 0, 0] == index, :, 1:]
    if not len(pairs) or boundary.shape != EXPECTED_SHAPE[1:]:
        raise ValueError("Expected native boundary contacts on slice 92")
    images = [planes[key][1] for key in HEADINGS]
    reference = images[0]
    low = float(min(a.min() for a in planes.values()))
    high = float(max(a.max() for a in planes.values()))
    window = dict(cmap="gray", vmin=low, vmax=high)
    place = "Axial z = 20 mm   ·   Index 92"
    scale = f"Shared T1 intensity scale {low:.4g} to {high:.5g}"

    fig, axes = _grid(1, "BrainWeb T1 at 5% noise", f"{place}   ·   {scale}")
    for ax, image in zip(axes.flat, images, strict=True):
        _show(ax, image, 0, **window)
    _save(fig, folder, 1)

    errors = _error_figure(
        folder,
        2,
        "Absolute reconstruction error",
        f"{place}   ·   Absolute difference from the reference at each voxel",
        reference,
        window,
        [np.abs(image - reference) for image in images[1:]],
    )

    fig, axes = _grid(
        3,
        "Detail around the reviewed grey–white matter interface",
        f"{place}   ·   60 × 60 mm   ·   x = 18 to 77 mm, y = −82 to −23 mm",
    )
    for ax, image in zip(axes.flat, images, strict=True):
        _show(ax, image[CROP], 0, **window)
        ax.set(xlim=(-5.5, 64.5), ylim=(-5.5, 64.5))
    _save(fig, folder, 3)

    fig, axes = _grid(
        4,
        "Fixed grey–white matter boundary",
        f"{place}   ·   All panels use the same discrete anatomical phantom",
    )
    for ax, image in zip(axes.flat, images, strict=True):
        _overlay(ax, image, boundary, window)
    fig.legend(
        handles=[
            Patch(
                color=BOUNDARY, label="Predefined GM–WM contacts on both tissue sides"
            )
        ],
        loc="lower center",
        frameon=False,
        borderaxespad=0.9,
    )
    _save(fig, folder, 4)

    contact_maps = [_contact_map(reference, image, pairs) for image in images[1:]]
    contrast = _error_figure(
        folder,
        5,
        "Absolute error in WM–GM contrast",
        f"{place}   ·   Mean absolute error of contacts at each endpoint"
        "   ·   Black indicates no contact",
        reference,
        window,
        contact_maps,
    )

    fig, axes = _grid(
        6,
        "Axial inspection at three fixed levels",
        f"Native 1 mm grid   ·   {scale}   ·   All noisy inputs at 5%",
    )
    for i, (z, k) in enumerate(zip(PLANES_MM, INDICES, strict=True)):
        axes[i, 0].set_ylabel(
            f"z = {z} mm\nIndex {k}",
            rotation=0,
            va="center",
            ha="right",
            labelpad=11,
            weight="bold",
            color=INK,
            size=10,
        )
        for ax, key in zip(axes[i], HEADINGS, strict=True):
            _show(ax, planes[key][i], 0, **window)
    _save(fig, folder, 6)

    return {
        "label": LABEL,
        "files": list(FILES),
        "dpi": DPI,
        "display_orientation": "Left on left, right on right, anterior above posterior",
        "boundary_overlay": "Fixed phantom boundary at 75% opacity",
        "axial_indices": list(INDICES),
        "z_mm": list(PLANES_MM),
        "crop_rows_stop_exclusive": [CROP[0].start, CROP[0].stop],
        "crop_columns_stop_exclusive": [CROP[1].start, CROP[1].stop],
        "grayscale_range": [low, high],
        "absolute_error_range": errors,
        "displayed_contrast_error_range": contrast,
        "shared_endpoints": "Mean of incident absolute pair errors, display only",
        "saturation": "None. Each linear scale spans all its displayed values.",
    }

"""Milestone 7 figures from unrounded table rows, without image processing."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

from .analysis_style import STYLE, STYLES

NOISE = (1, 3, 5, 7, 9)
PANELS = (
    (
        ("primary_psnr", "Tissue PSNR", "PSNR (dB)"),
        ("primary_ssim", "Tissue-centred SSIM", "SSIM (unitless)"),
    ),
    (
        ("secondary_psnr", "Whole-volume PSNR", "PSNR (dB)"),
        ("secondary_ssim", "Whole-volume SSIM", "SSIM (unitless)"),
    ),
    (
        ("boundary_mae", "Boundary MAE", "Mean absolute error (native units)"),
        (
            "non_interface_mae",
            "Non-interface MAE",
            "Mean absolute error (native units)",
        ),
    ),
    (
        (
            "boundary_contrast_error",
            "Boundary contrast error",
            "Mean absolute error (native units)",
        ),
        (
            "signed_contrast_bias",
            "Signed contrast bias",
            "Mean signed error (native units)",
        ),
    ),
)
NAMES = (
    "01_tissue",
    "02_whole_volume",
    "03_voxel_errors",
    "04_contrast",
    "05_discordance",
    "06_strength",
    "07_runtime",
)


def _series(cells, code):
    rows = sorted((r for r in cells if r["code"] == code), key=lambda r: r["noise"])
    if tuple(r["noise"] for r in rows) != NOISE:
        raise ValueError(f"Expected exactly five noise conditions for {code}")
    return rows


def _verify(line, x, y):
    if not np.array_equal(line.get_xdata(), x) or not np.array_equal(
        line.get_ydata(), y
    ):
        raise ValueError("Plotted coordinates differ from the numerical table")


def profiles(cells, number):
    """Use markers for the supplied noise levels, connecting only the same setting."""
    fig = Figure(figsize=(11.6, 5.35))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.08, right=0.984, bottom=0.26, top=0.885, wspace=0.28)
    for ax, tag, (field, title, unit) in zip(
        axes, "AB", PANELS[number - 1], strict=True
    ):
        ax.set_title(f"{tag}    {title}", loc="left")
        ax.set(xlabel="Noise level (%)", ylabel=unit, xticks=NOISE, xlim=(0.6, 9.4))
        ax.grid(axis="y")
        if field == "signed_contrast_bias":
            ax.axhline(0, lw=0.85, color="#667786")
        for code, (colour, marker, style) in STYLES.items():
            values = [row[field] for row in _series(cells, code)]
            (line,) = ax.plot(
                NOISE,
                values,
                color=colour,
                marker=marker,
                linestyle=style,
                label=code,
                markersize=8 if code == "U" else 6.7,
                zorder=4 if code == "U" else 3,
                lw=1.85,
                markerfacecolor="white" if code.endswith("2") else colour,
                markeredgewidth=1.35,
            )
            _verify(line, NOISE, values)
        if number == 3 or field == "boundary_contrast_error":
            ax.set_ylim(bottom=0)
        if number == 4 and field == "signed_contrast_bias":
            ax.set_ylim(top=max(ax.get_ylim()[1], 2))
    if number == 3:
        maximum = max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_ylim(0, maximum)
    labels = ("U  Control", "G1", "G2", "M1", "M2", "N1", "N2")
    fig.legend(
        axes[0].get_legend_handles_labels()[0],
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncols=7,
        columnspacing=2.1,
        handlelength=2.8,
    )
    return fig


def runtime(rows):
    """Separate repetitions along the category axis only."""
    fig = Figure(figsize=(12.9, 5.65))
    axes = fig.subplots(1, 5, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.215, top=0.88, wspace=0.12)
    codes = list(STYLES)[1:]
    if len(rows) != 30 or len({row["evaluation_id"] for row in rows}) != 30:
        raise ValueError("Expected 30 distinct sets of timings")
    for ax, n in zip(axes, NOISE, strict=True):
        ax.set_title(f"{n}% noise")
        ax.set_yscale("log")
        ax.set_xticks(range(6), codes)
        ax.set_xlim(-0.52, 5.52)
        ax.grid(axis="y")
        if ax is not axes[0]:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False)
        for j, code in enumerate(codes):
            row = next(r for r in rows if r["evaluation_id"] == f"n{n:02d}-{code}")
            colour, marker, _ = STYLES[code]
            values = [row[f"repeat_{i}_s"] for i in range(1, 4)]
            x = [j - 0.24, j, j + 0.24]
            (dots,) = ax.plot(
                x,
                values,
                linestyle="none",
                marker=marker,
                markersize=4.4,
                color=colour,
                markeredgewidth=0.35,
                markeredgecolor="white",
                zorder=3,
            )
            _verify(dots, x, values)
            # Stop the median bar between the first and last adjacent groups.
            xbar = [j - 0.405, j + 0.405]
            med = [row["median_seconds"]] * 2
            (bar,) = ax.plot(xbar, med, color="#111F30", lw=1.7, solid_capstyle="butt")
            _verify(bar, xbar, med)
    axes[0].set_ylabel("Full-volume filtering time (s, log scale)")
    axes[0].set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes[0].yaxis.set_minor_locator(NullLocator())
    times = [r[f"repeat_{i}_s"] for r in rows for i in range(1, 4)]
    axes[0].set_ylim(min(times) * 0.77, max(times) * 1.31)
    fig.legend(
        handles=[
            Line2D(
                [], [], ls="none", marker="o", color=STYLES["G1"][0], label="Gaussian"
            ),
            Line2D(
                [], [], ls="none", marker="^", color=STYLES["M1"][0], label="Median"
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="D",
                color=STYLES["N1"][0],
                label="Non-local means",
            ),
            Line2D([], [], lw=1.7, color="#111F30", label="Cell median"),
        ],
        loc="lower center",
        ncols=4,
        bbox_to_anchor=(0.5, 0.03),
        columnspacing=2.6,
    )
    return fig


def export(folder: Path, tables: dict):
    """Preserve plotted coordinates in both high-resolution and vector formats."""
    from .analysis_scatter import quality_figure, strength_figure

    folder.mkdir()
    with mpl.rc_context(STYLE):
        figures = [profiles(tables["cells"], n) for n in range(1, 5)]
        figures.extend(
            [
                quality_figure(tables["controls"]),
                strength_figure(tables["strengths"]),
                runtime(tables["timings"]),
            ]
        )
        for name, fig in zip(NAMES, figures, strict=True):
            for ext in ("png", "pdf"):
                metadata = {"CreationDate": None} if ext == "pdf" else {}
                with (folder / f"{name}.{ext}").open("xb") as stream:
                    fig.savefig(stream, format=ext, dpi=360, metadata=metadata)
            fig.clear()

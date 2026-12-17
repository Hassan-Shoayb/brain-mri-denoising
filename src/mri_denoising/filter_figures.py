"""Render local verification figures using only small, constructed float64 arrays."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .config import load_config
from .filter_config import load_filters
from .filters import filter_slice, filter_volume
from .nlm_checks import CASES, probe_image

INK, MUTED, GRID = "#162C43", "#44596D", "#DCE3EA"
BLUE, ORANGE = "#17668A", "#C74B13"


def _figure(number, title, subtitle, height=4.8):
    fig = Figure(figsize=(11, height), facecolor="white")
    fig.text(
        0.035,
        1 - 0.28 / height,
        f"SYNTHETIC SOFTWARE VERIFICATION    /    {number:02d}",
        weight="bold",
        color=BLUE,
        size=9,
    )
    fig.text(0.035, 1 - 0.65 / height, title, weight="bold", size=17, color=INK)
    fig.text(0.035, 1 - 0.93 / height, subtitle, size=10.5, color=MUTED)
    return fig


def _image(ax, data, limit, title):
    ax.imshow(data, vmin=0, vmax=limit, cmap="viridis", interpolation="none")
    ax.set_axis_off()
    ax.set_title(title, weight="bold", size=11, color=INK, pad=10)


def _profile(ax, x, series):
    """Hollow markers keep coincident pixel samples visible."""
    for (code, y), colour, marker in zip(
        series, [BLUE, ORANGE], ["o", "x"], strict=True
    ):
        ax.plot(x, y, color=colour, marker=marker, markerfacecolor="white", label=code)
    ax.grid(axis="y", color=GRID)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_ylabel("Intensity", color=INK)
    ax.legend(frameon=False, fontsize=9)


def _gaussian():
    source = np.zeros((21, 21))
    source[10, 10] = 1000
    fig = _figure(
        1,
        "Gaussian response to a single impulse",
        "1,000 at (10, 10) on a zero field   ·   Both 11 × 11 crops use a scale "
        "of 0 to 650.",
    )
    profile = fig.add_axes([0.68, 0.15, 0.29, 0.53])
    settings = load_filters()
    series = []
    for i, code in enumerate(("G1", "G2")):
        crop = filter_slice(source, code)[5:16, 5:16]
        ax = fig.add_axes([0.035 + i * 0.29, 0.08, 0.27, 0.62])
        sigma = settings[code].parameters["sigma"]
        _image(ax, crop, 650, f"{code}   ·   σ = {sigma}   ·   Peak {crop[5, 5]:.3f}")
        series.append((code, crop[5]))
    _profile(profile, np.arange(-5, 6), series)
    profile.set_title("Centre row", color=INK, weight="bold", size=11, pad=12)
    profile.set_xlabel("Column offset (pixels)", color=INK)
    return fig


def _median():
    source = np.full((19, 19), 400.0)
    source[5:14, 5:14] = 700
    source[2, 2], source[9, 9] = 1200, 0
    fig = _figure(
        2,
        "Median filtering of two isolated extremes",
        "Surrounding values are 400 in the outer field and 700 in the square.",
        height=5.3,
    )
    settings = load_filters()
    for i, code in enumerate(("U", "M1", "M2")):
        data = filter_slice(source, code)
        ax = fig.add_axes([0.035 + i * 0.318, 0.05, 0.294, 0.63])
        title = "U   ·   Input"
        if i:
            n = settings[code].parameters["size"][0]
            title = f"{code}   ·   {n} × {n} window"
        _image(ax, data, 1200, title)
        for j in (2, 9):
            ax.scatter(
                j, j, s=250, edgecolors="white", facecolors="none", linewidths=1.5
            )
            ax.text(
                j + 1.1,
                j,
                f"{data[j, j]:,.0f}",
                color="white",
                weight="bold",
                va="center",
                bbox=dict(facecolor=INK, edgecolor="none", pad=2),
            )
    return fig


def _step():
    source = np.full((41, 41), 500.0)
    source[:, 20:] = 560
    fig = _figure(
        3,
        "Pixel values across a vertical step",
        "Row 20   ·   The input (U) rises from 500 to 560 at column 20. "
        "Markers show sampled values.",
    )
    x = np.arange(13, 27)
    for i, (name, codes) in enumerate(
        [
            ("Gaussian", ("G1", "G2")),
            ("Median", ("M1", "M2")),
            ("Fast NLM", ("N1", "N2")),
        ]
    ):
        ax = fig.add_axes([0.075 + i * 0.317, 0.15, 0.26, 0.52])
        ax.step(x, source[20, x], where="mid", ls="--", color=INK, label="U")
        _profile(ax, x, [(code, filter_slice(source, code)[20, x]) for code in codes])
        ax.set_title(name, weight="bold", color=INK, size=11, pad=12)
        ax.set(xlabel="Column index", xticks=[13, 16, 20, 23, 26], ylim=(494, 566))
    return fig


def _nlm():
    fig = _figure(
        4,
        "Fast NLM response at the centre of a 41 × 41 image",
        "The outline marks (20, 20). Each unlabelled pixel has intensity zero.",
        height=5.25,
    )
    ax = fig.add_axes([0.035, 0.09, 0.93, 0.69])
    ax.set(xlim=(-13.5, 18), ylim=(6.5, -1.95))
    ax.set_axis_off()
    for x, label in [
        (0, "Input in multiples of h"),
        (13.5, "Observed centre intensity"),
    ]:
        ax.text(x, -1.52, label, ha="center", weight="bold", size=11, color=INK)
    codes = ("N1", "N2")
    settings = load_filters()
    strengths = [settings[code].parameters["h"] for code in codes]
    for j, (code, h) in enumerate(zip(codes, strengths, strict=True)):
        ax.text(
            11.4 + j * 4.2, -0.9, f"{code}   ·   h = {h:g}", ha="center", color=BLUE
        )
    for col in range(-8, 9, 2):
        ax.text(col, -0.9, str(col), ha="center", color=MUTED, size=9)
    for i, case in enumerate(CASES):
        images = [probe_image(code, case) for code in codes]
        vertical = case in ("up", "down")
        line = images[0][:, 20] if vertical else images[0][20]
        label = f"Single {case}" if case.endswith("h") else case.capitalize()
        ax.text(-13.5, i, label, va="center", weight="bold", color=INK)
        for x, value in enumerate(line[12:29] / strengths[0], start=-8):
            fill = GRID if not value else BLUE if value == 1 else ORANGE
            ax.add_patch(
                Rectangle(
                    (x - 0.46, i - 0.35),
                    0.92,
                    0.7,
                    fc=fill,
                    ec=INK if x == 0 else "none",
                )
            )
            if value:
                text = "h" if value == 1 else f"{value:g}h"
                ax.text(
                    x,
                    i,
                    text,
                    color="white",
                    weight="bold",
                    size=8,
                    ha="center",
                    va="center",
                )
        for j, (code, image) in enumerate(zip(codes, images, strict=True)):
            response = filter_slice(image, code)[20, 20]
            ax.text(
                11.4 + j * 4.2,
                i,
                f"{response:.8f}",
                color=INK,
                ha="center",
                va="center",
                family="monospace",
                size=10.5,
            )
    fig.text(
        0.035,
        0.08,
        "Offsets use columns for left, right and single probes, rows for up and down.",
        color=MUTED,
        size=10,
    )
    return fig


def _axial():
    rows, cols = np.indices((21, 29))
    source = np.zeros((3, 21, 29))
    source[0, :, 7:12] = 800
    source[1, (rows - 10) ** 2 + (cols - 14) ** 2 < 36] = 800
    source[2, 10:15, :] = 800
    changed = source.copy()
    changed[1] = 0
    changed[1, 3:10, 4:25] = 800
    fig = _figure(
        5,
        "Independent processing along axis 0",
        "Only slice 1 changes in the input. Captions compare G2 outputs exactly.",
        height=6.1,
    )
    first, second = (filter_volume(volume, "G2") for volume in (source, changed))
    for i in range(3):
        x = 0.185 + i * 0.27
        _image(fig.add_axes([x, 0.45, 0.24, 0.31]), first[i], 800, f"Slice {i}")
        _image(fig.add_axes([x, 0.11, 0.24, 0.31]), second[i], 800, "")
        same = np.array_equal(first[i], second[i])
        fig.text(
            x + 0.12,
            0.055,
            "Identical" if same else "Changed",
            ha="center",
            color=BLUE if same else ORANGE,
            weight="bold",
            size=11,
        )
    for y, label in [
        (0.60, "G2 output from\noriginal input"),
        (0.26, "G2 output from\nmodified input"),
    ]:
        fig.text(0.035, y, label, weight="bold", color=INK, va="center")
    return fig


def make_figures(output_dir: Path) -> None:
    """Generate deterministic diagnostics from synthetic fixtures only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, draw in [
        ("01_gaussian", _gaussian),
        ("02_median", _median),
        ("03_step", _step),
        ("04_nlm", _nlm),
        ("05_axial", _axial),
    ]:
        draw().savefig(output_dir / f"{name}.png", dpi=240)


if __name__ == "__main__":
    make_figures(load_config().results / "figures" / "filters")

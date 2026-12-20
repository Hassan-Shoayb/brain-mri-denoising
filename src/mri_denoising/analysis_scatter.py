"""Unrounded paired changes for RQ2 and RQ3, without displacement of points."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .analysis_style import STYLES

_INK = "#172D40"
_MUTED = "#506578"
_ERROR = "boundary_contrast_error"
_YLABEL = "Δ boundary contrast error (native units)"


def _coordinates(rows, metric):
    points = np.asarray(
        [(row[f"{metric}_delta"], row[f"{_ERROR}_delta"]) for row in rows],
        dtype=float,
    ).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("Cannot display missing or infinite paired changes")
    return points


def _markers(ax, rows, metric, flagged, size=63):
    """Check the actual artist coordinates against the original paired rows."""
    labels = []
    for code in STYLES:
        group = [r for r in rows if r["code"] == code]
        if not group:
            continue
        color, marker, _ = STYLES[code]
        points = _coordinates(group, metric)
        artist = ax.scatter(
            *points.T,
            s=size,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.7,
            label=code,
            zorder=3,
        )
        if not np.array_equal(artist.get_offsets(), points):
            raise ValueError(
                f"Plot coordinates differ from the paired table for {code}"
            )
        labels.extend(row["evaluated"] for row in group)
    if len(set(labels)) != len(rows):
        raise ValueError("Unexpected or duplicate comparison in scatter plot")
    if flagged:
        ring = ax.scatter(
            *_coordinates(flagged, metric).T,
            s=2.7 * size,
            edgecolors=_INK,
            linewidths=1,
            facecolors="none",
            zorder=4,
        )
        if not np.array_equal(ring.get_offsets(), _coordinates(flagged, metric)):
            raise ValueError("Incorrect highlight positions")


def _axes(ax):
    ax.grid(True, linewidth=0.6, color="#E2E8ED")
    ax.axhline(0, color=_MUTED, linewidth=1.1)
    ax.axvline(0, color=_MUTED, linewidth=1.1)


def _quadrants(ax, points, first):
    """Leave space above and below the observations for direction labels."""
    _axes(ax)
    for data, setter, margin in zip(
        points.T, (ax.set_xlim, ax.set_ylim), (0.125, 0.15), strict=True
    ):
        low, high = min(0, data.min()), max(0, data.max())
        gap = (high - low or 1) * margin
        setter(low - gap, high + gap)
    for x, ha, dx in [(0.025, "left", "↓"), (0.975, "right", "↑")]:
        for y, dy in [(0.945, "↑"), (0.055, "↓")]:
            ax.text(
                x,
                y,
                f"{first} {dx}   Error {dy}",
                ha=ha,
                va="center",
                transform=ax.transAxes,
                color=_MUTED,
                size=9.2,
            )


def _legend(fig, codes, highlight):
    handles = [
        Line2D(
            [],
            [],
            color=STYLES[code][0],
            marker=STYLES[code][1],
            markersize=7,
            linestyle="none",
            label=label,
        )
        for code, label in codes.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=_INK,
            marker="o",
            markerfacecolor="none",
            markersize=10,
            linestyle="none",
            label=highlight,
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=len(handles),
        handletextpad=0.3,
        columnspacing=2.0,
        bbox_to_anchor=(0.5, 0.014),
    )


def _detail(ax, zoom, rows, metric, flagged):
    """Expand the neighbourhood of zero enough to include all discordant cases."""
    points = _coordinates(rows, metric)
    span = np.max(np.abs(points), axis=0)
    # These are display fractions, never comparison tolerances.
    scale = np.where(span > 0, span, 1)
    lower = -scale * [0.09, 0.04]
    upper = scale * [0.05, 0.08]
    if flagged:
        upper = np.maximum(upper, 1.55 * _coordinates(flagged, metric).max(axis=0))
    ax.add_patch(
        Rectangle(
            lower,
            *(upper - lower),
            fill=False,
            edgecolor=_MUTED,
            linestyle=(0, (3, 2)),
            linewidth=1,
            zorder=2,
        )
    )
    _axes(zoom)
    zoom.set_xlim(lower[0], upper[0])
    zoom.set_ylim(lower[1], upper[1])
    zoom.set_title("Detail near zero", loc="left", fontsize=11, pad=6)
    inside = [
        r
        for r, xy in zip(rows, points, strict=True)
        if np.all((lower <= xy) & (xy <= upper))
    ]
    _markers(zoom, inside, metric, flagged)
    for row, pos in zip(flagged, _coordinates(flagged, metric), strict=True):
        left = pos[0] > (lower[0] + upper[0]) / 2
        zoom.annotate(
            f"{row['evaluated']}   ({pos[0]:+.4g})",
            pos,
            xytext=(-21 if left else 15, 7),
            textcoords="offset points",
            va="center",
            ha="right" if left else "left",
            color=_INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
            weight="bold",
            size=10,
            arrowprops=dict(arrowstyle="-", color=_MUTED, shrinkB=7, lw=0.9),
        )


def quality_figure(controls):
    """Figure 5. Each primary score against contact error at matching noise."""
    if len(controls) != 30:
        raise ValueError("Expected 30 filtered versus control comparisons")
    fig = Figure(figsize=(12.2, 8.3), facecolor="white")
    grid = fig.subplots(2, 2, height_ratios=[1.8, 1])
    fig.subplots_adjust(
        left=0.085, right=0.977, top=0.922, bottom=0.15, hspace=0.43, wspace=0.19
    )
    for (ax, zoom), metric, title, label in zip(
        grid.T,
        ("primary_psnr", "primary_ssim"),
        ("A    Tissue PSNR", "B    Tissue-centred SSIM"),
        ("Δ tissue PSNR (dB)", "Δ tissue SSIM (unitless)"),
        strict=True,
    ):
        flagged = [
            r
            for r in controls
            if r[f"{metric}_direction"] == "increase"
            and r[f"{_ERROR}_direction"] == "increase"
        ]
        ax.set_title(title, loc="left")
        _quadrants(ax, _coordinates(controls, metric), "Score")
        _markers(ax, controls, metric, flagged, size=38)
        _detail(ax, zoom, controls, metric, flagged)
        for panel in (ax, zoom):
            panel.set_xlabel(label)
    grid[0, 0].set_ylabel(_YLABEL)
    grid[1, 0].set_ylabel("Δ boundary contrast\nerror (native units)")
    _legend(fig, {c: c for c in STYLES if c != "U"}, "Discordant")
    return fig


def strength_figure(strengths):
    """Figure 6. Larger minus smaller parameter in each family and noise row."""
    if len(strengths) != 15:
        raise ValueError("Expected 15 within-method comparisons")
    fig = Figure(figsize=(9.5, 6.35), facecolor="white")
    ax = fig.subplots()
    fig.subplots_adjust(left=0.105, right=0.972, bottom=0.19, top=0.96)
    metric = "non_interface_mae"
    flagged = sorted(
        [r for r in strengths if r["trade_off"]],
        key=lambda r: r[f"{_ERROR}_delta"],
    )
    _quadrants(ax, _coordinates(strengths, metric), "MAE")
    _markers(ax, strengths, metric, flagged)
    ax.set_xlabel("Δ non-interface MAE (native units)")
    ax.set_ylabel(_YLABEL)
    for i, row in enumerate(flagged):
        ax.annotate(
            f"{row['evaluated']} − {row['baseline']}",
            (row[f"{metric}_delta"], row[f"{_ERROR}_delta"]),
            xytext=(0.415, 0.72 + (i - (len(flagged) - 1) / 2) * 0.085),
            textcoords="axes fraction",
            ha="center",
            va="center",
            weight="bold",
            size=10,
            color=_INK,
            arrowprops=dict(arrowstyle="-", color=_MUTED, shrinkB=7, lw=0.95),
        )
    _legend(fig, {f"{c}2": f"{c}2 − {c}1" for c in "GMN"}, "Trade-off")
    return fig

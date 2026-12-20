"""Exact coordinates, zoom and annotation checks using synthetic changes only."""

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.text import Annotation

from mri_denoising.analysis_scatter import quality_figure, strength_figure


def _rows(strength=False):
    rows = []
    for noise in (1, 3, 5, 7, 9):
        for family in "GMN":
            for level in "2" if strength else "12":
                code = family + level
                base = family + "1" if strength else "U"
                n = len(rows)
                rows.append(
                    {
                        "evaluated": f"n{noise:02d}-{code}",
                        "baseline": f"n{noise:02d}-{base}",
                        "noise": noise,
                        "code": code,
                        "primary_psnr_delta": 0.12345678901234 if n == 0 else -n / 5,
                        "primary_psnr_direction": "increase" if n == 0 else "decrease",
                        "primary_ssim_delta": 1e-7 if n == 1 else -(n + 1) / 100,
                        "primary_ssim_direction": "increase" if n == 1 else "decrease",
                        "boundary_contrast_error_delta": (2 - n) / 17,
                        "boundary_contrast_error_direction": (
                            "increase" if n < 2 else "tie" if n == 2 else "decrease"
                        ),
                        "non_interface_mae_delta": n - 0.5,
                        "trade_off": n == 0,
                    }
                )
    return rows


def _plotted(ax):
    return sorted(
        tuple(point)
        for artist in ax.collections
        if not artist.get_label().startswith("_")
        for point in artist.get_offsets()
    )


def _annotations(ax):
    return [text for text in ax.texts if isinstance(text, Annotation)]


def test_every_control_pair_and_unrounded_coordinates_in_full_and_detail():
    rows = _rows()
    fig = quality_figure(rows)
    for col, field in enumerate(("primary_psnr_delta", "primary_ssim_delta")):
        ax, detail = fig.axes[col], fig.axes[col + 2]
        expected = sorted((r[field], r["boundary_contrast_error_delta"]) for r in rows)
        assert _plotted(ax) == expected
        assert _plotted(detail) == [
            (x, y)
            for x, y in expected
            if detail.get_xlim()[0] <= x <= detail.get_xlim()[1]
            and detail.get_ylim()[0] <= y <= detail.get_ylim()[1]
        ]
        assert any(np.all(np.asarray(line.get_xdata()) == 0) for line in ax.lines)
        assert any(np.all(np.asarray(line.get_ydata()) == 0) for line in ax.lines)
        (annotation,) = _annotations(detail)
        assert annotation.get_text().startswith(rows[col]["evaluated"])
        assert annotation.xy[0] == rows[col][field]
        assert annotation.xy[1] == rows[col]["boundary_contrast_error_delta"]


def test_strength_pairs_keep_both_ids_and_change_directions():
    rows = _rows(strength=True)
    (ax,) = strength_figure(rows).axes
    assert _plotted(ax) == sorted(
        (r["non_interface_mae_delta"], r["boundary_contrast_error_delta"]) for r in rows
    )
    (annotation,) = _annotations(ax)
    assert annotation.get_text() == f"{rows[0]['evaluated']} − {rows[0]['baseline']}"
    assert annotation.xy == (-0.5, 2 / 17)


def test_runtime_artist_check_detects_displaced_marker(monkeypatch):
    scatter = Axes.scatter

    def shifted(ax, *args, **kwargs):
        points = scatter(ax, *args, **kwargs)
        points.set_offsets(points.get_offsets() + 1e-9)
        return points

    monkeypatch.setattr(Axes, "scatter", shifted)
    with pytest.raises(ValueError, match="coordinates"):
        quality_figure(_rows())


def test_no_silent_drops_substitutions_or_duplicate_records():
    rows = _rows()
    with pytest.raises(ValueError, match="30"):
        quality_figure(rows[1:])
    with pytest.raises(ValueError, match="15"):
        strength_figure(_rows(True)[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        quality_figure(rows[:-1] + [rows[0]])
    rows[0]["primary_psnr_delta"] = None
    with pytest.raises(ValueError, match="missing"):
        quality_figure(rows)

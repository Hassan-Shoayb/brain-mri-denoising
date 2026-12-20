"""Render local numerical evidence and figure captions from unrounded records."""

from .analysis_figures import NAMES
from .analysis_stats import METRICS
from .pilot_outputs import _table

LABELS = dict(
    zip(
        (*METRICS, "median_seconds"),
        (
            "Tissue PSNR",
            "Tissue SSIM",
            "Whole PSNR",
            "Whole SSIM",
            "Boundary MAE",
            "Non-interface MAE",
            "Contrast error",
            "Signed bias",
            "Median time",
        ),
        strict=True,
    )
)
SHORT = ["T PSNR", "T SSIM", "W PSNR", "W SSIM", "B MAE", "NI MAE", "CE", "Bias"]
CAPTIONS = (
    "Tissue reconstruction in the BrainWeb T1 phantom. A shows PSNR (dB) "
    "from pooled squared error in grey and white matter. B shows mean SSIM "
    "at valid centres in that tissue. Higher values indicate greater agreement "
    "with the noise-free reference.",
    "Whole-volume reconstruction in the BrainWeb T1 phantom. A shows PSNR "
    "(dB) across all voxels. B shows mean SSIM across all valid window centres. "
    "Both include regions outside grey and white matter. Higher values indicate "
    "greater reference agreement.",
    "Voxel errors in the BrainWeb T1 phantom. A shows mean absolute error "
    "at unique grey–white boundary voxels. B shows it in the remaining grey "
    "and white matter. Both use the same native intensity scale. Lower is closer "
    "to the reference.",
    "Adjacent tissue contrasts in the BrainWeb T1 phantom. A shows mean absolute "
    "contrast error. B shows signed bias, the mean of evaluated minus reference "
    "white-minus-grey contrasts. Negative values indicate a downward shift. "
    "Each distinct in-plane contact contributes once, in native intensity units.",
    "Tissue quality and boundary fidelity in one BrainWeb T1 phantom. Each upper "
    "panel shows all 30 filtered changes from the same-noise control. The vertical "
    "axis shows change in mean absolute contact contrast error (native units). "
    "A uses tissue PSNR change (dB) and B uses tissue SSIM change. Rings identify "
    "score increases with larger error. Lower panels enlarge the dashed boxes "
    "without moving any points. Labels give cell ID and score change.",
    "Strength changes in one BrainWeb T1 phantom. Each point is the higher "
    "minus lower setting within one method and noise level. Both axes use "
    "native intensity units. Rings identify reduced non-interface voxel MAE "
    "with increased mean absolute grey–white contrast error. The 15 comparisons "
    "use the lower setting as baseline.",
    "Full-volume filtering time for the BrainWeb T1 phantom. Each group shows "
    "three successive timed passes from left to right and a horizontal median "
    "bar. Panels share a logarithmic seconds axis. Each pass covered 181 axial "
    "planes on one Intel Mac reporting battery power and Low Power Mode. "
    "Unfiltered controls have no filtering time.",
)
KEY = (
    "G1/G2 denote Gaussian σ of 0.5/1 pixel, M1/M2 median windows of 3×3/5×5, "
    "and N1/N2 fast non-local means with h of 20/40 native units."
)


def _number(value, signed=False):
    return "NA" if value is None else format(value, "+.7f" if signed else ".7f")


def _ids(items):
    return ", ".join(items) or "—"


def _deltas(rows):
    return _table(
        ["Evaluated", "Baseline", *["Δ " + k for k in SHORT]],
        [
            [
                p["evaluated"],
                p["baseline"],
                *(_number(p[m + "_delta"], True) for m in METRICS),
            ]
            for p in rows
        ],
    )


def _profiles(t):
    yield "## RQ1 · Reconstruction, anatomy and time"
    yield (
        "Each row is one pooled volume. T denotes combined grey and white matter, "
        "W the whole volume, B the unique boundary voxels and NI non-interface "
        "tissue. PSNR uses dB and SSIM is dimensionless. MAE, boundary contrast "
        "error (CE) and signed contrast bias use native intensity units. "
        "Bias keeps the sign of evaluated minus reference WM−GM contrast. "
        "Time is the median of three full-volume filtering passes in seconds."
    )
    yield _table(
        ["ID", *SHORT, "Time (s)"],
        [[c["evaluation_id"], *(_number(c[k]) for k in LABELS)] for c in t["cells"]],
    )
    yield "### Extremes at each noise level"
    yield (
        "The preferred direction applies separately to each measure. Controls "
        "participate wherever defined. Tied IDs share the reported extreme."
    )
    yield _table(
        ["Noise", "Measure", "Preferred", "Best ID", "Value", "Worst ID", "Value"],
        [
            [
                f"{r['noise']}%",
                LABELS[r["metric"]],
                r["preferred"],
                _ids(r["best_ids"]),
                _number(r["best_value"]),
                _ids(r["worst_ids"]),
                _number(r["worst_value"]),
            ]
            for r in t["rankings"]
        ],
    )
    yield "### Signed contrast bias by numerical value, without ranking fidelity"
    yield _table(
        ["Noise", "Minimum ID", "Minimum", "Maximum ID", "Maximum"],
        [
            [
                f"{r['noise']}%",
                _ids(r["minimum_ids"]),
                _number(r["minimum_value"]),
                _ids(r["maximum_ids"]),
                _number(r["maximum_value"]),
            ]
            for r in t["bias"]
        ],
    )


def _quality(t):
    yield "## RQ2 · Quality and boundary fidelity"
    yield (
        "Each change is filtered minus unfiltered at the same noise level. "
        "Discordance means that a score rises while CE also rises. The denominator "
        "includes every score increase with a defined CE change, including CE ties. "
        "Ties use the symmetric absolute and relative tolerances of 10⁻¹²."
    )
    rows = []
    for d in t["discordance"]:
        q = {
            (r["quality_direction"], r["error_direction"]): r["count"]
            for r in t["quadrants"]
            if r["score"] == d["score"]
        }
        counts = [
            q[a, b] for a in ("increase", "decrease") for b in ("decrease", "increase")
        ]
        rows.append(
            [
                LABELS[d["score"]],
                d["total_filtered"],
                *counts,
                d["quality_ties"],
                sum(v for (_, b), v in q.items() if b == "tie"),
                d["missing_comparisons"],
                f"{d['numerator']}/{d['denominator']}",
                _number(d["percentage"]),
            ]
        )
    yield _table(
        [
            "Quality",
            "Total",
            "Q↑ CE↓",
            "Q↑ CE↑",
            "Q↓ CE↓",
            "Q↓ CE↑",
            "Q ties",
            "CE ties",
            "Missing",
            "Discordance",
            "%",
        ],
        rows,
    )
    yield (
        "Tie columns count each variable separately. Missing counts any incomplete "
        "pair of directions. The [full cross-tabulation](tables/quadrants.csv) "
        "includes every combination, including empty ones."
    )
    for d in t["discordance"]:
        yield f"### {LABELS[d['score']]}"
        yield f"Eligible ({d['denominator']}) — {_ids(d['eligible_ids'])}."
        yield _table(
            ["Quality", "CE", "Count", "Filtered IDs"],
            [
                [
                    r["quality_direction"] or "NA",
                    r["error_direction"] or "NA",
                    r["count"],
                    _ids(r["ids"]),
                ]
                for r in t["quadrants"]
                if r["score"] == d["score"] and r["count"]
            ],
        )
    yield "### All 30 changes from control"
    yield _deltas(t["controls"])
    yield "### Individual discordant cases"
    yield (
        "Each case appears once. Absolute Δ is the magnitude of the signed "
        "change. Error % is 100 × Δ divided by the original absolute error, "
        "undefined at zero. Signed bias stays in native units. A gain position "
        "of 1 is the smallest positive gain for that score and region."
    )
    for key in dict.fromkeys(e["evaluated"] for e in t["effects"]):
        effects = [e for e in t["effects"] if e["evaluated"] == key]
        yield f"#### {key} compared with {effects[0]['baseline']}"
        gains = []
        for e in effects:
            if e["discordant_for_score"]:
                m = e["metric"]
                values = sorted(
                    c[m + "_delta"]
                    for c in t["controls"]
                    if c[m + "_direction"] == "increase"
                )
                rank = 1 + values.index(e["delta"])
                gains.append(f"{LABELS[m]} ({rank} of {len(values)})")
        yield "Discordant scores and gain positions — " + _ids(gains) + "."
        yield _table(
            ["Measurement", "Control", "Filtered", "Δ", "Absolute Δ", "Error %"],
            [
                [
                    LABELS[e["metric"]],
                    _number(e["control"]),
                    _number(e["filtered"]),
                    _number(e["delta"], True),
                    _number(e["absolute_delta"]),
                    _number(e["relative_error_percent"], True),
                ]
                for e in effects
            ],
        )


def _strength(t):
    yield "## RQ3 · Higher minus lower strength"
    yield (
        "Each row changes the predefined setting within a family and noise "
        "level. Negative NI MAE change with positive CE change qualifies. "
        "These pairs do not enter RQ2."
    )
    rows = t["strengths"]
    yield _deltas(rows)
    eligible = [r for r in rows if r["trade_off"] is not None]
    flagged = [r for r in rows if r["trade_off"]]
    yield "### Lower non-interface MAE with higher contact error"
    yield (
        f"{len(flagged)} of {len(eligible)} defined pairs "
        f"({100 * len(flagged) / len(eligible):.4f}%) qualify. "
        "Percentages use the lower setting as baseline."
    )
    yield _table(
        ["Higher", "Lower", "Δ NI MAE", "NI %", "Δ CE", "CE %", "Δ Bias"],
        [
            [
                r["evaluated"],
                r["baseline"],
                *(
                    _number(r[k], True)
                    for k in (
                        "non_interface_mae_delta",
                        "non_interface_mae_percent",
                        "boundary_contrast_error_delta",
                        "boundary_contrast_error_percent",
                        "signed_contrast_bias_delta",
                    )
                ),
            ]
            for r in flagged
        ],
    )


def _cost(t):
    yield "## CPU cost · Historical wall-clock measurements"
    yield (
        "Seconds in the recorded shuffled order. Range is the longest minus "
        "shortest pass in a cell. All 60 before/after samples indicated battery "
        "power and Low Power Mode on the Intel Mac. Timings depend on these "
        "conditions. Each group followed one untimed warm-up."
    )
    rows = t["timings"]
    yield _table(
        ["Order", "Cell", "Pass 1", "Pass 2", "Pass 3", "Median", "Range"],
        [
            [
                r["position"],
                r["evaluation_id"],
                *(
                    f"{r[k]:.9f}"
                    for k in (
                        "repeat_1_s",
                        "repeat_2_s",
                        "repeat_3_s",
                        "median_seconds",
                        "range_seconds",
                    )
                ),
            ]
            for r in rows
        ],
    )
    yield "### Median time across noise levels"
    ranges = []
    for code in sorted({r["evaluation_id"].split("-")[1] for r in rows}):
        group = sorted(
            (r["median_seconds"], r["evaluation_id"])
            for r in rows
            if r["evaluation_id"].endswith("-" + code)
        )
        ranges.append(
            [
                code,
                group[0][1],
                f"{group[0][0]:.9f}",
                group[-1][1],
                f"{group[-1][0]:.9f}",
            ]
        )
    yield _table(["Setting", "Shortest ID", "Seconds", "Longest ID", "Seconds"], ranges)


def write_report(folder, tables, revision, run):
    """Keep the numerical report, figure links and captions portable."""
    report = [
        "# Milestone 7 · BrainWeb results analysis",
        "Shaibu Hassan · Noise reduction and grey–white matter boundary "
        "preservation in simulated brain MRI",
        f"Accepted run `{run}`. Analysis revision `{revision}`.",
        "The same noise-free T1 reference applies throughout. In each nXX ID, "
        "XX gives the supplied noise percentage. U is the unfiltered control. "
        + KEY
        + " Values are rounded only for display. See the "
        "[full-precision records](tables/analysis.json).",
        *_profiles(tables),
        *_quality(tables),
        *_strength(tables),
        *_cost(tables),
        "## Scientific figures",
    ]
    captions = []
    for i, (name, text) in enumerate(zip(NAMES, CAPTIONS, strict=True), 1):
        if i <= 4:
            text += " U is unfiltered. Lines connect observed noise levels only."
        caption = f"**Figure {i}.** {text} {KEY}"
        captions.append(caption)
        report.extend(
            [
                f"![Figure {i}](figures/{name}.png)",
                caption,
                f"[Vector PDF](figures/{name}.pdf)",
            ]
        )
    report.extend(
        [
            "## Verification and limits",
            "The [manifest](manifest.json) records the inventory checks, agreement "
            "with the archived comparisons and discordance summaries, and checks of "
            "plotted coordinates. [Output hashes](checksums.json) cover the report, "
            "figures, captions and tables.",
            "One simulated anatomy and one supplied realisation per noise level "
            "limit these descriptions to this run. Repetitions, contacts and slices "
            "provide no additional subjects. Discrete in-plane contacts omit "
            "through-plane and mixed-tissue detail. Residual noise affects CE, "
            "opposing errors can cancel in signed bias, and SSIM windows can include "
            "other tissues. No clinical or population inference follows.",
        ]
    )
    for filename, parts in (("report.md", report), ("captions.md", captions)):
        with (folder / filename).open("x", encoding="utf-8") as stream:
            stream.write("\n\n".join(parts) + "\n")

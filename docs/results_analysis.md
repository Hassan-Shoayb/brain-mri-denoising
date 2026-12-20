# Milestone 7 · Reproducing the descriptive analysis

Shaibu Hassan accepted [Milestone 6](experiment_log.md#full-run-verification)
after AI-assisted review. Only the recorded full experiment is eligible.
The pilot and the repeated timing passes add no experimental observations.
[Revision 2](experimental_protocol.md) and the [metric definitions](metrics.md)
remain unchanged.

## Run locally

Use the locked environment and a clean checkout. The accepted directory
`results/full_experiment/full-20261217T175756Z-422eca98/` must already
exist locally. A public clone supports the synthetic tests without these files.

```sh
uv run --locked pytest -q tests/test_analysis*.py
uv run --locked python -m mri_denoising.analysis analyse
```

The command accepts no alternative run or algorithm settings. It checks
the SHA-256 of the original inventory, verifies all 86 entries and records
file hashes and modification times, including Finder metadata when present.
It repeats these checks after analysis, including on failure. It checks
the original execution revision, configuration and dependency lock. It
reads each cell's pooled JSON values and timing records. It never calculates
from rounded Markdown or loads image arrays for analysis. File hashing reads
the original bytes. There is no filtering, benchmark or optimisation step.

The command prints the new directory under
`results/analysis/m7-<commit prefix>-<sequence>/`. Each invocation reserves
a fresh directory. Only use completed outputs with a verified
`manifest.json` and `checksums.json`. The manifest records source and
analysis revisions. All generated files remain local.

## How to read the tables

The report links the full-precision `tables/analysis.json`. Nine CSV tables
preserve each numerical field on reload. Lists of IDs use spaces in CSV.
`NA` means undefined, `+inf` and `-inf` retain infinity. Presentation
rounding occurs after comparisons. IDs encode noise percentage and setting,
for example `n03-G1`.

- **RQ1.** `cells.csv` contains all 35 volume records. At each noise level
  `rankings.csv` retains both extrema and tied identifiers, including the
  unchanged control. Higher PSNR and SSIM and lower absolute errors are
  preferred. A shorter median represents less elapsed filtering time.
  Control time is undefined. `bias.csv` records signed extrema separately.
  Negative bias means the mean evaluated WM−GM contrast shifted downward
  relative to the reference. Opposite local shifts can cancel.
- **RQ2.** `controls.csv` uses filtered minus same-noise control.
  `quadrants.csv` enumerates all joint directions for each score, including
  ties and missing values. `discordance.csv` preserves the IDs, numerators
  and denominators for tissue and whole-volume PSNR and SSIM separately.
  Divide the number of score increases accompanied by a contrast error
  increase by all score increases with a defined contrast comparison.
  An error tie is eligible. A score tie is ineligible. An empty denominator
  gives NA. `effects.csv` lists each distinct discordant cell once per
  measurement with both values and the signed and absolute changes.
  For the three absolute errors, relative change is 100 times the signed
  change divided by the baseline error, with NA for a zero baseline.
  The position of a gain among positive changes for its own score and
  region describes scale without setting a relevance threshold.
- **RQ3.** `strengths.csv` uses higher minus lower predefined setting
  within the same method and noise level. The flag requires both a
  decrease in non-interface MAE and an increase in boundary contrast
  error. The baseline for percentages here is the lower setting.
  These comparisons stay outside all four RQ2 denominators.
- **Cost.** `timings.csv` retains all three recorded passes, their median
  and range in seconds, in the original shuffled order. The analysis
  checks nanoseconds against saved seconds and recomputes every median.
  The Intel Mac reported battery power and Low Power Mode before and
  after every timed group. Thermal and scheduling effects were uncontrolled.

## Verification and display

The analysis reconstructs paired changes directly from pooled records.
It uses symmetric relative and absolute tolerances of 10⁻¹² before
rounding and preserves revision 2 infinity and missing-value behaviour.
It verifies the archived IDs, changes, directions and all four discordance
summaries, including eligibility. Bias differences come directly from the
signed cell values. A second pass in reverse input order checks
reproducibility. Sorting separately verifies the reported extremes.

`report.md` includes the figures and `captions.md` supplies standalone
captions. `figures/` contains 360 DPI PNGs and vector PDFs. Each marker
or line is checked against its table coordinates. Detail panels repeat
points near zero at a larger scale without displacement. Runtime symbols
are offset horizontally by repetition only. Their common vertical scale
is logarithmic. Inspect both export formats for labels and legibility.

All descriptions apply to one simulated anatomy and one supplied noise
realisation per level. Contacts are in-plane, anatomical labels are
discrete and local SSIM windows may include other tissues. Contrast error
can reflect residual noise. Neither slices nor timings represent independent
subjects. The analysis gives no clinical thresholds or population inference.

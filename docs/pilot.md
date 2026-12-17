# Controlled BrainWeb pilot at 5% noise

**PILOT — TECHNICAL VALIDATION ONLY**

Shaibu Hassan authorised exactly seven full-volume cells to check the
integration of the existing [filters](filtering.md), [regions](anatomical_regions.md)
and [measurements](metrics.md). The [protocol](experimental_protocol.md)
remains at revision 2. The approval of Milestone 4B followed AI-assisted
technical and mathematical review. The [decision log](decision_log.md)
records the limits of the researcher's authorisation.

The researcher subsequently approved this pilot after AI-assisted review
of the report and all six figures. The [full experiment](full_experiment.md)
uses the existing pilot as a reproduction check only.

## Reproduction and safeguards

Use the implementation commit recorded in the [experiment log](experiment_log.md)
and the existing verified local files. A fresh clone contains no images.
Do not download, replace or regenerate inputs as part of this procedure.
Use the locked Python 3.11.15 environment in a clean checkout. For a
software-only check, run `uv run --locked pytest -q`. Ordinary tests
cannot launch the pilot.

Only for an authorised reproduction of the fixed pilot, run from the root

```sh
uv run --locked python -m mri_denoising.pilot run-5pct
```

The [entry point](../src/mri_denoising/pilot.py) accepts no overrides.
It requires `pilot.authorised: true` and `protocol.execution_authorised:
false` in [experiment.yaml](../configs/experiment.yaml). Both the pilot
list and the 5% matrix row must match the seven ordered IDs below.
SHA-256 pins cover the complete configuration, defaults, source checksum
baseline and lock file. Even a change to whitespace in these files
requires investigation before use. Never update pins to bypass a failure.

Before numerical imports, the entry point requests a single thread for
OpenMP, OpenBLAS, MKL, Accelerate, NumExpr and BLIS. One CPU worker processes
cells sequentially. The settings record requested limits. They cannot
establish the internal thread count of every library. No random numbers
enter the image processing. The default seed remains 42. No warm-up,
timing repetitions, parameter search or study-wide discordance calculation
is performed. Future benchmarking still excludes YAML loading and parsing.

## Preflight

1. Require a clean Git revision, ignored output path, locked environment,
   dependency checks, Ruff checks, the full ordinary suite and both
   read-only tests in `tests/verify_brainweb.py` and `tests/verify_regions.py`.
2. [Verify the sources](../src/mri_denoising/pilot_inputs.py) against all
   seven local SHA-256 baselines and the acquisition manifest. Other noise
   rows enter only these read-only checks. The existing MINC loader checks
   the per-plane conversion from stored codes against NiBabel's decoding.
3. Bind `t1_icbm_normal_1mm_pn0_rf0.mnc.gz` to the reference,
   `t1_icbm_normal_1mm_pn5_rf0.mnc.gz` to the noisy input and
   `phantom_1.0mm_normal_crisp.mnc.gz` to discrete categories. Require finite
   float64 MRI data and the [verified grid](dataset_validation.md), including
   the full affine, 1 mm spacing, SAR orientation and axial axis 0.
4. Open `data/processed/regions/regions.npz` with `allow_pickle=False`.
   Compare its dimension names, affine, seven Boolean masks and complete
   ordered pair array with the discrete model and a fresh in-memory
   reconstruction. Independently check all four neighbours of each GM
   voxel. Verify approved totals and slice coverage. Never write the archive.
5. Keep all source arrays read-only and fingerprint their contents. Stop on
   any disagreement. The preflight and final checks also compare file hashes.

## One pass through the seven cells

[The runner](../src/mri_denoising/pilot_run.py) uses `n05-U`, `n05-G1`,
`n05-G2`, `n05-M1`, `n05-M2`, `n05-N1` and `n05-N2` in that order.
All seven calls start from the same original decoded noisy array. The
existing volume interface enumerates axis 0 and writes each independently
processed plane back to the same index. No evaluation information reaches
the filters. Check shape, dtype, finiteness, independent storage, exact
control equality and bit-for-bit agreement with separate slice calls at
indices 62, 92 and 122. The affine locates those views at −10, 20 and 50 mm.

One evaluation context fixes the full reference range and validates the
anatomy for reuse. Retain counts, sums and values for all 181 planes per
cell and their pooled volume measurements. Keep undefined measurements
as NA. [Independent checks](../src/mri_denoising/pilot_checks.py) derive
denominators from masks and pairs, intersect the combined mask with the
five-pixel interior for SSIM, and check volume pooling and the signed
bias bound. Whole-image SSIM requires 6,406,857 centres.

Direct volume reductions cross-check tissue MSE and both MAEs. For contrast,
subtract the reference from the evaluated volume first, then take the WM
residual minus the GM residual for every contact. Verify both its mean
and its mean absolute value. At each inspection plane, select the eligible
boundary centre nearest the image centre, breaking ties in row-major order.
Calculate the [weighted 11 × 11 formula](metrics.md) directly and compare
with the library map. Check both slice means as well. Use the approved
symmetric absolute and relative tolerances of 10⁻¹².

## Local records and inspection

Each execution exclusively creates `results/pilot/<run-id>/`. The UTC
timestamp and random identifier suffix name the directory only. Each
cell is saved and checked before the next cell runs. Full filtered arrays
are discarded after checking and extracting the three display planes.

| Local artifact | Contents |
| --- | --- |
| `preflight.json` | Git revision, software checks, hardware, dependencies, configuration text, input evidence and hashes |
| `n05-*.json` | One record per cell with full precision, sufficient statistics, all per-slice values and independent checks |
| `comparisons.json` | Six same-noise and three higher-minus-lower comparisons with unrounded deltas and directions |
| `tables.md` | Descriptive tables rounded for reading |
| `figures/` | Six local PNGs, excluded from Git |
| `manifest.json` | Execution provenance, counts and exact display settings |
| `checksums.json` | SHA-256 of every other completed artifact in the run |
| `failure.json` | Stage, affected ID when applicable and error for an interrupted run |

JSON records use `"NA"`, `"+inf"` and `"-inf"` explicitly. Each file is
reloaded and the measurement records are decoded and compared with their
in-memory values. Require the checksum inventory and no failure marker
before accepting a run. Preserve partial runs for diagnosis. Use a new
ID and recorded revision for an authorised rerun. A scientific change
requires review before proceeding.

[Figure code](../src/mri_denoising/pilot_figures.py) uses one linear
grayscale range across all 24 inspection planes. Left appears on the
left, with anterior at the top. Figures 1–5 use index 92. Figure 1 shows
all eight views. Figure 2 shows absolute voxel errors. Figure 3 uses rows
44–103 and columns 108–167 inclusive, extending the previously reviewed
10 × 10 patch by 25 voxels on every side. Figure 4 overlays the identical
fixed phantom boundary on every image. It shows no estimated segmentation.
Figure 5 assigns each absolute pair discrepancy to both endpoints and
averages incident discrepancies at shared voxels for display only.
Numerical comparisons retain each pair once. Each error figure uses
a shared linear scale from zero through its displayed maximum without
saturation. Figure 6 shows all three fixed axial levels.

One simulated phantom and one noisy realisation cannot establish clinical
effectiveness or performance across noise levels. Discrete labels simplify
tissue mixtures, in-plane contacts exclude axial neighbours and residual
noise can affect contrast error. Keep all outcomes. Do not select methods,
tune strengths or decide hypotheses from this technical pilot.

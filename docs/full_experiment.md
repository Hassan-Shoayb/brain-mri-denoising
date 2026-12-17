# Milestone 6 execution guide

Shaibu Hassan approved the 5% pilot after AI-assisted technical, mathematical
and visual review and authorised the predefined full study. All five noise
conditions use [revision 2](experimental_protocol.md) without amendment.
The earlier observations at 5% have no role in setting strengths, excluding
cells or determining the inspection location.

## Scope and reproduction

The [permission file](../configs/full_experiment.yaml) authorises only the
dedicated [full runner](../src/mri_denoising/full_experiment.py). It pins
the scientific configuration, anatomical archive and historical pilot.
The [design file](../configs/experiment.yaml) is byte-identical to the
[historical pilot version](https://github.com/Hassan-Shoayb/brain-mri-denoising/blob/39a503ee1be0944bc406adee614ea648aacea933/configs/experiment.yaml).
Its disabled general execution flag, historical comments and seven-cell
pilot gate remain intact. The full command requires both pinned files
and accepts no method, noise, order or configuration overrides.

Use the execution revision in the [experiment log](experiment_log.md),
a clean checkout on the approved Intel Mac, the locked Python 3.11.15
environment, the original [local data](dataset_validation.md), the
[regions archive](anatomical_regions.md) and the complete [pilot](pilot.md)
output tree. A public clone alone supports the ordinary synthetic tests.
Do not regenerate missing inputs during a run.

From the project root, the following checks perform no research evaluation.

```sh
uv lock --check --offline
uv pip check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked pytest -q tests/verify_brainweb.py tests/verify_regions.py
```

For an authorised full execution, prefer stable AC power, close heavy
workloads and use the explicit command below. The process-scoped sleep
assertion ends with the command. No global power setting is changed.

```sh
caffeinate -i uv run --locked python -m mri_denoising.full_experiment run-35
```

The command repeats the checks, verifies Git integrity and confirms that
the version, lock, source identities, matrix, seed and software agree.
It checks the ignored output path and requires space for all 30 native
float64 volumes plus one GiB. It validates the historical inventory
before reading the 17 pilot artifacts. Every MINC file is checked for
checksum, manifest identity, decoding, spacing, orientation and physical
grid. The seven masks and ordered contacts must agree with reconstruction
from the model, including every anatomical total and SSIM denominator.
A failed check stops processing. Each attempt gets an exclusive UTC run
directory. If execution fails, retain it with its failure record and
completed cells. Investigate, document and commit any correction before
a separately identified rerun. Scientific changes require review.

## Timing and quality evaluation

One sequential process requests one thread through OpenBLAS, MKL, OpenMP,
Accelerate, NumExpr and BLIS environment variables before numerical imports.
The settings are requests. System activity, thermal behaviour and library
internals may still affect timing. The runner samples load averages, power
source and reported mode around each filtered cell.

1. Save the row-major order without controls and its single shuffle with
   a fresh NumPy PCG64 generator seeded at 42. Measure the five unchanged
   controls first, with runtime NA.
2. For each shuffled ID, resolve its approved settings once outside the
   clock. Use the original read-only noisy volume for one untimed warm-up
   and three timed passes. The [benchmark](../src/mri_denoising/benchmark.py)
   and ordinary interface share the same filter loop. Only the in-memory
   operation, including output allocation and the 181 independent axial
   planes, lies between the two monotonic `perf_counter_ns` calls.
3. Retain each duration and the median in seconds. Check the four raw
   array hashes outside the clock. Use the first timed output for quality
   measurements regardless of its duration. Timing repeats contribute
   no extra anatomical observations.
4. Verify indices 62, 92 and 122 against separate slice calls. Use one
   [evaluation context](metrics.md) with the range derived from the
   complete decoded 0% volume. Check read-only inputs, ordered planes,
   all denominators, empty-region handling, pooled sums and the bias bound.
   Compare tissue and whole-volume MSE, both MAEs, contrast error and
   signed bias with direct volume reductions. The contact check subtracts
   the GM residual from the WM residual. Independently check a Gaussian
   SSIM window on each of the three planes using the pilot centre rule.
   Apply the symmetric absolute and relative tolerances of 10⁻¹².
5. After verifying completeness, calculate the 30 same-noise and 15
   within-family changes. Only the former enter the four descriptive
   discordance proportions. Keep quality increases with defined contrast
   error changes in each denominator, including error ties. Only increased
   contrast error contributes to the numerator. Keep exact IDs and
   missing reasons. These fractions describe one simulated anatomy.
6. Compare the newly measured 5% cells with the historical record,
   including source and output hashes, counts, full-precision volumes,
   slices, special values and paired changes. Exclude timings. Report
   any difference explicitly. The pilot contributes no study cells.

## Local records

Each `results/full_experiment/<run-id>/` directory contains the following
records. All are excluded from public Git tracking.

| Path | Contents |
| --- | --- |
| `preflight.json`, `manifest.json` and two YAML snapshots | Commit, software checks, configuration hashes, data provenance, geometry, hardware and execution conditions |
| `order.json` | Original and shuffled filtered IDs, plus preceding controls |
| `cells/<id>.json` | One evaluation, all 181 slices, sufficient statistics, timing and independent checks |
| `volumes/<id>.npz` | Filtered `data` in native float64, evaluation ID, affine in mm, dimension names, orientation and voxel spacing. Load with `allow_pickle=False`. Original control volumes remain in the source collection. |
| `verification.json` and `pilot_reproduction.json` | Numerical discrepancies, maxima and exact pilot comparison |
| `comparisons.json` and `discordance.json` | Paired changes, directions, descriptive counts and qualifying IDs |
| `tables.md` and six CSV files | Readable tables plus full-precision volumes, slices, timings, two comparison sets and discordance |
| `figures/` | Eight panels per noise level at native index 92, z = 20 mm. One linear grayscale range spans all displayed planes. Markers follow the native SAR grid. |
| `checksums.json` | File hashes for the completed run excluding the inventory itself |

The writers verify reloads. JSON and CSV preserve `NA`, `+inf` and `-inf`
explicitly. Use the original precision for comparisons. Display rounding
and grayscale scaling have no effect on the measurements.

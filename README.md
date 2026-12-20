# Noise Reduction and Grey–White Matter Boundary Preservation in Simulated Brain MRI: A Comparative Evaluation of Classical Denoising Methods

**Research in progress — Milestone 6 accepted. Milestone 7 descriptive analysis awaits researcher review.**

**Researcher** — Shaibu Hassan ([Hassan-Shoayb](https://github.com/Hassan-Shoayb))

This project asks whether better image-quality scores consistently coincide
with better preservation of the boundary between grey matter (GM) and white
matter (WM) in simulated brain MRI.

## Milestone 7 — Descriptive analysis and scientific visualisation

The [analysis guide](docs/results_analysis.md) describes how to reproduce
the local tables and seven figures from the accepted full run. The command
checks the source inventory before and after analysis. It reads the saved
measurements and timings without running any filters or benchmarks.
Ordinary tests use synthetic records. The numerical report, CSV files,
PNGs and vector PDFs stay outside public Git tracking.

## Milestone 6 — Full experiment and controlled CPU timing

The [full run](docs/experiment_log.md#full-run-verification) passed
the technical checks. The 5% records reproduced the earlier pilot exactly.
The Mac reported battery power and Low Power Mode at all benchmark samples.
The [execution guide](docs/full_experiment.md) explains the separate
[authorisation](configs/full_experiment.yaml), the unchanged revision 2
design and the read-only checks on the historical pilot. Only the explicit
full-study command can launch the benchmark. Ordinary tests use synthetic
inputs and simulated clock values. Measurements, timing records, output
volumes and technical inspection figures stay local.

## Milestone 5 — Controlled 5% pilot

Shaibu Hassan authorised one technical pilot with the predefined 5% input.
All seven cells passed the technical checks. The [run record](docs/experiment_log.md)
links the implementation revision and describes the local verification.
See the [pilot guide](docs/pilot.md) for the procedure. Shaibu Hassan
approved the pilot after AI-assisted technical, mathematical and visual
review of the report and all six figures. The full study measured the
5% condition afresh and checked it against this record.

## Milestone 4B — Evaluation metrics and mathematical verification

The [metric guide](docs/metrics.md) explains the formulas, eligibility rules
and independent synthetic checks. A single reference range applies across
slices and configurations. Voxel errors count each eligible location once.
Contrast errors count each distinct GM–WM contact once. Comparisons match
each setting with its unchanged control at the same noise level.

Run the focused checks after [installation](#install-the-foundation).

```sh
uv run --locked pytest -q tests/test_metrics.py tests/test_metric_validation.py tests/test_ssim.py tests/test_comparisons.py
```

Shaibu Hassan approved Milestone 4B following AI-assisted technical and
mathematical review. The ordinary test suite continues to use synthetic
fixtures and cannot launch the pilot.

## Milestone 4A — Filter implementation and synthetic verification

The seven approved settings are implemented for independent 2D axial
processing. The [filtering guide](docs/filtering.md) explains the input
checks, independent numerical predictions and observed behaviour of the
locked fast NLM kernel. Run these checks from the repository root after
[installation](#install-the-foundation). They use synthetic arrays only.

```sh
uv run --locked pytest -q
uv run --locked python -m mri_denoising.nlm_checks
uv run --locked python -m mri_denoising.filter_figures
```

Milestone 4A is complete. On 17 December 2026 the supervisor confirmed
approval of the implementation and all five synthetic verification figures
after visual inspection. The figures remain local in `results/figures/filters/`.

## Milestone 3B — Approved experimental protocol

The [experimental protocol](docs/experimental_protocol.md) and
[machine-readable design](configs/experiment.yaml) specify a paired
comparison at 1%, 3%, 5%, 7% and 9% noise. Each level has one unchanged
control and two settings each for Gaussian, median and non-local means
filtering. The 0% volume serves only as the reference.

The primary question is whether improvements in peak signal-to-noise
ratio (PSNR) and structural similarity (SSIM) consistently coincide with
better GM–WM boundary fidelity. The plan distinguishes
intensity errors at individual voxels from contrast errors at adjacent
GM–WM pairs. All hypotheses are untested. The literature review continues.
Revision 2 records the supervisor's decisions on numerical ties, fast NLM,
CPU timing and the planned descriptive analysis.

## Milestone 3A — Approved anatomical evaluation regions

The supervisor approved Milestones 1, 2 and 3A. All six dataset figures
and seven anatomical inspection figures have been reviewed.

The approved strategy processes each of the 181 axial slices independently.
A GM–WM pair consists of a grey matter voxel (label 2) and a white matter
voxel (label 3) directly adjacent along a row or column in the same slice.
The boundary contains both endpoints of every pair. A voxel can belong to
several pairs but appears only once in the mask. The remaining GM and WM
voxels form the non-interface tissue mask.

With the verified local BrainWeb collection and the environment below, run
these commands from the repository root.

```sh
uv run --locked python -m mri_denoising.anatomy
uv run --locked pytest -q tests/verify_regions.py
```

The [anatomical region guide](docs/anatomical_regions.md) explains the
checks and how to interpret the outputs. Keep the masks and pairs
(`data/processed/regions/regions.npz`), counts (`results/tables/regions/`)
and inspection figures (`results/figures/regions/`) local.

## Research objectives

- Compare reconstruction quality across methods and noise levels.
- Examine whether better conventional scores coincide with smaller
  GM–WM boundary contrast errors.
- Describe how the two predefined settings within each method affect
  reconstruction and boundary fidelity.

## Milestone 2 — Dataset acquisition and technical validation

The approved collection comprises six T1-weighted simulations of BrainWeb’s
original normal brain phantom at 0%, 1%, 3%, 5%, 7% and 9% noise, plus its
discrete tissue map. These conditions share one anatomy. They cannot establish
performance across patients.

Use the existing collection when available. For a new checkout without
data, the [data guide](data/README.md) describes staged acquisition. The
[validation guide](docs/dataset_validation.md) describes the physical grid,
intensity scaling, tissue checks and separate tests for downloaded data.
Volumes and inspection figures remain local.

## Install the foundation

Use Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The baseline uses uv 0.11.21 and CPython 3.11.15. The project also permits
Python 3.12. A CPU is sufficient. The initial install requires internet access.
Anyone can clone this public repository without signing in.

```sh
git clone https://github.com/Hassan-Shoayb/brain-mri-denoising.git
cd brain-mri-denoising
uv sync --locked
```

For an existing checkout, start in the repository root and run just
`uv sync --locked`. uv reads `.python-version`, obtains the interpreter if
needed and creates an isolated `.venv/`. It installs the package in editable
mode along with the scientific and development dependencies. Use
`uv run --locked` to run commands inside that environment without activation.

## Verify the installation

Run these commands in the repository root.

```sh
uv run --locked python --version
uv pip check
uv run --locked pytest -q tests/test_smoke.py
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The smoke test imports the package and scientific libraries, loads the
configuration and checks the lengths of two rows of a small numerical array.
The default suite uses synthetic fixtures and runs without BrainWeb files.
It checks software behavior. Use the separate, opt-in checks in the
[validation guide](docs/dataset_validation.md) to verify local data.

### Using a CPU runtime in Google Colab

In a fresh runtime, clone the repository and enter its root.

```python
!git clone https://github.com/Hassan-Shoayb/brain-mri-denoising.git
%cd brain-mri-denoising
```

If uv is unavailable, bootstrap it in a cell with `%pip install uv==0.11.21`.
Then run `!uv sync --locked` and `!uv run --locked pytest -q`. The commands
use the project's virtual environment. Ordinary notebook cells still use
Colab's kernel. Keep credentials out of notebook cells and outputs.

## Reproducibility

[pyproject.toml](pyproject.toml) declares compatible version ranges.
[uv.lock](uv.lock) records exact dependency versions and artifact hashes for
the supported interpreters and platforms. `--locked` fails if the lock needs
updating. Keep the lock with the code and use `uv pip list` to inspect the
installed versions. Record the Git commit, interpreter, platform and
configuration for any future approved run.

| Library | Python 3.11 baseline | Purpose |
| --- | --- | --- |
| NumPy | 2.4.6 | Arrays and seeded random number generation |
| SciPy | 1.17.1 | Numerical routines, including the smoke test's vector norms |
| Matplotlib | 3.11.2 | Local inspection figures |
| pandas | 3.1.2 | Tabular data and future summaries |
| scikit-image | 0.26.0 | Image processing utilities |
| NiBabel | 5.5.0 | Neuroimaging file and spatial metadata handling |
| PyYAML | 6.0.5 | Reading YAML configuration |
| pytest | 9.2.0 | Automated software checks |
| Ruff | 0.17.7 | Linting and formatting checks |

[configs/default.yaml](configs/default.yaml) specifies paths relative to the
repository root, a provisional seed of `42` and console logging settings.
The defaults loader leaves global random state unchanged and creates no
files. A separate [filter settings loader](src/mri_denoising/filter_config.py)
reads the approved methods from `configs/experiment.yaml`. The
benchmark shuffle has its own approved seed of 42 in that file. Use a
local generator for reproducible synthetic inputs.

```python
import numpy as np

from mri_denoising import configure_logging, load_config

settings = load_config()
configure_logging(settings)
rng = np.random.default_rng(settings.random_seed)
```

## Repository guide

| Path | Contents |
| --- | --- |
| [src/mri_denoising/](src/mri_denoising/) | Configuration, BrainWeb acquisition, volume checks, anatomical regions, filters, metrics and paired comparisons |
| [configs/](configs/) | Project defaults, archive checksums and the separate [experimental design](configs/experiment.yaml) |
| [tests/](tests/) | Synthetic checks and opt-in tests for local BrainWeb data |
| [data/](data/) | Data guide and local storage for originals and derivatives |
| [notebooks/](notebooks/) and [experiments/](experiments/) | Reserved for future approved work |
| [results/](results/) | Local figures and tables, excluded from Git |
| [docs/](docs/) | [Research overview](docs/research_overview.md), [decision log](docs/decision_log.md) and [experiment log](docs/experiment_log.md) |
| [AGENTS.md](AGENTS.md) | Instructions for future Codex sessions |
| [.gitignore](.gitignore) | Exclusions for data, outputs, secrets and local environments |

## Dataset acknowledgement

McGill University's [BrainWeb Simulated Brain Database](https://brainweb.bic.mni.mcgill.ca/)
provides the simulated volumes and anatomical model. No clinical patient scans
are included. See the [validation guide](docs/dataset_validation.md) for
citation information.

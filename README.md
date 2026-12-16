# Noise Reduction and Anatomical Detail Preservation in Brain MRI: A Comparative Evaluation of Classical Denoising Techniques

**Research in progress — project foundation established. Experimental evaluation pending.**

**Researcher** — Shaibu Hassan ([Hassan-Shoayb](https://github.com/Hassan-Shoayb))

This project asks whether improvements in conventional image-quality scores
consistently coincide with better preservation of anatomical detail in
simulated brain MRI. A whole-image score can be compared with errors near
tissue boundaries to examine that question.

## Research objectives and proposed approach

- Compare Gaussian, median and non-local means filtering on simulated
  T1-weighted brain MRI.
- Examine whether changes in peak signal-to-noise ratio (PSNR) and structural
  similarity index (SSIM) agree with changes in anatomical boundary-region error.
- Compare processing time and inspect the spatial distribution of errors visually.

These are proposals awaiting researcher approval. A possible T2-weighted
extension remains undecided. Milestone 1 contains configuration, documentation
and synthetic software checks only. No MRI data, denoising methods, evaluation
code or experimental results are included.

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
The full suite includes that test and checks paths, logging and random number
repeatability. No checks require MRI files. Passing them establishes software
readiness only.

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
| Matplotlib | 3.11.2 | Plotting and future figure preparation |
| pandas | 3.1.2 | Tabular data and future summaries |
| scikit-image | 0.26.0 | Image processing utilities |
| NiBabel | 5.5.0 | Neuroimaging file and spatial metadata handling |
| PyYAML | 6.0.5 | Reading YAML configuration |
| pytest | 9.2.0 | Automated software checks |
| Ruff | 0.17.7 | Linting and formatting checks |

[configs/default.yaml](configs/default.yaml) specifies paths relative to the
repository root, a provisional seed of `42` and console logging settings.
Loading the configuration neither changes global random state nor creates
files. Use a local generator to reproduce a sequence in the same environment.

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
| [src/mri_denoising/](src/mri_denoising/) | Importable package and configuration loader |
| [configs/](configs/) | Project defaults, with no experimental parameters |
| [tests/](tests/) | Synthetic smoke test and configuration checks |
| [data/](data/) | Data guide and empty `raw/` and `processed/` directories |
| [notebooks/](notebooks/) and [experiments/](experiments/) | Reserved for future approved work |
| [results/](results/) | Empty `figures/` and `tables/` directories for local outputs |
| [docs/](docs/) | [Research overview](docs/research_overview.md), [decision log](docs/decision_log.md) and [experiment template](docs/experiment_log.md) |
| [AGENTS.md](AGENTS.md) | Instructions for future Codex sessions |
| [.gitignore](.gitignore) | Exclusions for data, outputs, secrets and local environments |

## Dataset acknowledgement

The proposed source is the [BrainWeb Simulated Brain Database](https://brainweb.bic.mni.mcgill.ca/)
at McGill University. Its simulated MRI volumes are distinct from clinical
patient scans. The [data guide](data/README.md) links to the volume selector
and anatomical model and describes how to document future acquisition.

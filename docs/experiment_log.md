# Experiment log

For each future approved run, copy the blank record below and give it a
unique ID. Retain previous records. If a run fails, describe the failure
and leave unmeasured values blank.

## Milestone 5 · 17 December 2026

**PILOT — TECHNICAL VALIDATION ONLY**

| Field | Record |
| --- | --- |
| Run ID | `pilot-5pct-20261217T124541Z-3e161ff0` |
| Authorisation and operator | Shaibu Hassan authorised the restricted pilot following AI-assisted technical and mathematical review of Milestone 4B. Codex executed the command on the existing local Mac. |
| Objective | Verify the end-to-end software, spatial integrity, numerical stability and record completeness for the 5% condition. |
| Dataset | BrainWeb original normal T1 ICBM magnitude simulation at 1 mm, RF 0%. Reference 0%, noisy input 5%, original discrete model and existing region archive. See [source identities](../configs/brainweb_sha256.json) and the local preflight record. |
| Implementation | [39a503ee1be0944bc406adee614ea648aacea933](https://github.com/Hassan-Shoayb/brain-mri-denoising/commit/39a503ee1be0944bc406adee614ea648aacea933) on a clean checkout |
| Protocol and configuration | [Revision 2](experimental_protocol.md), [experiment.yaml](../configs/experiment.yaml), SHA-256 `1256be23e38ea6fe2ae93006b56fa9903e592b79d8873a93d18329335aba0a1e`. No overrides. |
| Order and settings | `n05-U`, `n05-G1`, `n05-G2`, `n05-M1`, `n05-M2`, `n05-N1`, `n05-N2`. Unchanged control, Gaussian 0.5 and 1.0 pixels, median 3 × 3 and 5 × 5, fast NLM h = 20 and 40. Each cell used the same decoded input. |
| Randomness | Seed 42 retained. No stochastic image processing or generated noise. |
| Hardware and execution | Intel Core i7-9750H, 16 GiB RAM, macOS 15.4.1 x86_64, battery power at launch, one sequential CPU worker. Requested one numerical thread where controllable. No runtime benchmark. |
| Software | Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, scikit-image 0.26.0. [uv.lock](../uv.lock) SHA-256 `721f6dc5cf27bfe09e77fa311184fc2207830a19110960a9366b588a802ca026`. |
| Reproduction | Follow the [pilot guide](pilot.md) using the execution revision and verified local inputs. The explicit command was `uv run --locked python -m mri_denoising.pilot run-5pct`. |
| Technical status | Passed on the first run. All seven volume records, 1,267 ordered slice records, six same-noise comparisons and three within-method comparisons were retained. |
| Local outputs | `results/pilot/pilot-5pct-20261217T124541Z-3e161ff0/` contains `preflight.json`, the seven cell JSON files, `comparisons.json`, `tables.md`, `figures/`, `manifest.json` and `checksums.json`. Numerical outcomes and inspection images remain local. |
| Limitations and deviations | No protocol deviation, failed cell or rerun. One simulated anatomy and one noisy realisation. The full experiment, study-wide discordance analysis and benchmark remain disabled. Pilot review is pending. |

### Verification record

- The locked dependencies, Ruff checks, 413 ordinary tests and both
  read-only data tests passed. All seven local source hashes, the acquisition
  manifest, MINC scaling and native spatial correspondence passed verification.
  Every archived mask and ordered contact matched the in-memory reconstruction.
- All seven outputs preserved the native grid, finite float64 values and
  the original input arrays. The unchanged control matched the decoded
  input exactly. All three inspection planes for every cell matched separate
  slice calls. The anatomical denominators, reference range, handling of
  empty regions and signed bias bound passed all checks.
- Direct volume reductions, residual-based contact discrepancies and
  independent Gaussian-weighted SSIM window calculations agreed within
  the approved tolerance. The full-precision files reloaded correctly.
  All 17 entries in the output checksum inventory were verified.
- Codex visually inspected the six inspection figures for panel completeness,
  orientation, fixed locations, legends, shared scales and overlay placement.
  No apparent display misalignment required a change. This was a software
  inspection. Researcher review remains pending.

## Experiment record template

| Field | Entry |
| --- | --- |
| Experiment ID | |
| Date and operator | |
| Research objective or question | |
| Dataset version, source and input checksums | |
| Code commit | |
| Configuration file and any overrides | |
| Algorithm and settings | |
| Random seed | |
| Hardware and runtime platform | |
| Software environment (OS, Python, dependency lock revision) | |
| Command or steps to reproduce | |
| Results and output locations | |
| Observations | |
| Limitations and deviations from the approved plan | |

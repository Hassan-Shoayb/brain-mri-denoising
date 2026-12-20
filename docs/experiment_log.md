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
| Limitations and deviations | No protocol deviation, failed cell or rerun. One simulated anatomy and one noisy realisation. The pilot authorisation excluded the full experiment, study-wide discordance analysis and benchmarking. |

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
  inspection. Shaibu Hassan subsequently approved the pilot after
  AI-assisted technical, mathematical and visual review of the full
  report and all six figures.

## Milestone 6 · 17 December 2026

| Field | Record |
| --- | --- |
| Run ID | `full-20261217T175756Z-422eca98` |
| Execution | Codex ran the explicit command on the existing Intel Mac on 17 December 2026, 17:57:56 to 18:11:31 UTC. The saved records were audited and the figures inspected on 20 December. |
| Authority and objective | Following approval of the pilot, Shaibu Hassan authorised the complete predefined matrix, CPU timing, verification and descriptive tables. The pilot had been seen. No scientific parameter or cell changed in response. |
| Implementation | [b4dcb374a7f9fbd66736730966974c6f052d5bb6](https://github.com/Hassan-Shoayb/brain-mri-denoising/commit/b4dcb374a7f9fbd66736730966974c6f052d5bb6), clean main branch at execution |
| Configuration | [Revision 2](experimental_protocol.md) and [experiment.yaml](../configs/experiment.yaml) retained the pilot digest above. The separate [Milestone 6 permission](../configs/full_experiment.yaml) had SHA-256 `e5d5aff649bb1c636b57faad3415d51a1d3814b642290e9df65d004fe6c30e08`. No overrides. |
| Inputs | [Verified BrainWeb originals](../configs/brainweb_sha256.json), normal T1 ICBM magnitude phantom, 1 mm isotropic, RF 0%. Sole 0% reference, 1%, 3%, 5%, 7% and 9% inputs, original discrete anatomy and unchanged region archive. |
| Procedures | Five unchanged controls, then one PCG64 shuffle with seed 42 of the 30 row-major filtered IDs. For each filtered cell, one untimed warm-up and three complete measured passes. The first timed output supplied quality measurements after matching all four hashes. Median wall-clock seconds, control runtime NA. |
| Environment | Intel Core i7-9750H, six physical cores, 12 logical processors, 16 GiB RAM, macOS 15.4.1 x86_64. One CPU worker with one thread requested per numerical library. Python 3.11.15 and the same locked dependencies as the pilot. |
| Local records | `results/full_experiment/full-20261217T175756Z-422eca98/` contains the [documented artifacts](full_experiment.md#local-records). The realised order, load samples, measurements, comparisons, discordance summaries, filtered volumes and five figures stay local. |
| Reproduction | Follow the [execution guide](full_experiment.md) at the implementation commit. The command was `caffeinate -i uv run --locked python -m mri_denoising.full_experiment run-35`. |
| Limitations | The Mac was on battery at launch despite the preference for AC. Battery power and Low Power Mode were reported before and after every filtered block. No global settings changed. System load, thermal conditions and library thread enforcement were outside direct control. One simulated anatomy. |
| Status | Complete on the first run, no failed or omitted cell and no scientific protocol change. Shaibu Hassan accepted Milestone 6 on 20 December 2026 after AI-assisted technical, mathematical and visual review of the complete report and all five figures. The [subsequent analysis](results_analysis.md) reuses this run without adding experimental observations. |

### Full-run verification

- The locked environment, Git checks, Ruff, 457 ordinary tests and two
  read-only integration tests passed. All source hashes, the manifest,
  MINC scaling, native spatial correspondence, seven reconstructed masks
  and every ordered contact matched the approved inputs.
- All 35 evaluation records, 6,335 axial records, 90 timed repetitions,
  30 control comparisons, 15 strength comparisons and four descriptive
  discordance summaries were present. All numerical checks passed the
  approved tolerance. Control identity, input integrity, pooled counts,
  independent residual and SSIM checks and the three slice calls per
  cell passed.
- The fresh 5% subset exactly reproduced the historical outputs,
  measurements, counts, slices and nine paired comparisons. The original
  17-file inventory remained intact. Pilot records contributed no extra
  observations.
- The post-run audit rechecked all 86 inventory entries, reloaded all
  30 native output volumes and matched all six CSV exports to the JSON
  records. Codex visually checked the five fixed-location figures for
  panel completeness, labels, orientation and shared scaling. The 7%
  figure has extra bottom margin with unchanged panel scale and geometry.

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

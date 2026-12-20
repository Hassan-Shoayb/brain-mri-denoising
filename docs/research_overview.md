# Research overview

**Noise Reduction and Grey–White Matter Boundary Preservation in Simulated Brain MRI: A Comparative Evaluation of Classical Denoising Methods**

**Researcher** — Shaibu Hassan

## Motivation and problem statement

A denoised image could resemble a reference more closely overall while losing
detail where grey matter (GM) meets white matter (WM). A whole-image score
may miss local differences at this interface. This study asks whether
changes in conventional image-quality scores consistently agree with
changes in GM–WM boundary preservation.

## Objectives and research questions

Compare reconstruction quality across noise levels, examine whether
conventional scores track GM–WM boundary fidelity, and describe the
effect of changing strength within each method.

- **RQ1** — How do Gaussian filtering, median filtering and non-local means compare in reconstruction quality across different MRI noise levels?
- **RQ2 (primary)** — Do improvements in PSNR and SSIM consistently correspond to improved grey–white matter boundary fidelity?
- **RQ3** — How does filtering strength influence the relationship between noise reduction and boundary preservation?

The [protocol](experimental_protocol.md) records three untested hypotheses
and the approved plan for descriptive comparisons.

## Approved dataset for Milestone 2

The approved source is McGill University's [BrainWeb Simulated Brain
Database](https://brainweb.bic.mni.mcgill.ca/). The selection covers
[T1-weighted simulations](https://brainweb.bic.mni.mcgill.ca/selection_normal.html)
of the original normal brain phantom under the ICBM protocol. The six
noise levels (0%, 1%, 3%, 5%, 7% and 9%) share 1 mm slices, 1 mm isotropic
spacing and 0% intensity non-uniformity.

The matching [discrete anatomical model](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html)
assigns one tissue label to each voxel. All six images represent the same
underlying anatomy, so they cannot be counted as six independent subjects.
The approved scope excludes other phantoms and MRI sequences.

## Approved anatomical regions for Milestone 3A

The primary strategy treats all 181 axial slices independently. Each slice
uses four-connected neighbours, meaning only horizontal and vertical
contacts. The boundary includes both voxels of every direct contact between
labels 2 (GM) and 3 (WM). A voxel can participate in several distinct pairs.
The mask counts that voxel once. Separate GM and WM boundary masks identify
the two sides. Removing the boundary from the union of GM and WM leaves
non-interface tissue.

The [region guide](anatomical_regions.md) describes the construction and
validation. The labels define region membership independently of MRI
intensities. The noise-free T1 image provides the anatomical backdrop for
inspection.

## Planned evaluation

Each noisy volume supplies an unchanged control and six filtered versions
in the [planned matrix](../configs/experiment.yaml). The two strengths
per method are fixed before evaluation. Filters receive only the noisy
axial slice and their settings. Labels and the reference are reserved for
evaluation.

| Measure | What it describes |
| --- | --- |
| Peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) | Reconstruction quality in combined GM and WM, with whole-image scores reported separately |
| Boundary and non-interface mean absolute error | Intensity mismatch at distinct voxels in each region |
| Boundary contrast error and signed bias | Magnitude and direction of the change in WM minus GM intensity across each direct contact relative to the reference |
| CPU wall-clock time | Time required to filter the full volume, excluding file operations, configuration parsing, plotting and evaluation |

The analysis pairs each filtered cell with its own noise-level control.
A quality score increase alongside greater boundary contrast error would
indicate a potential trade-off. Among cells with an increased quality
score and a defined boundary contrast error comparison, the planned
discordance proportion counts the fraction with increased contrast error.
Report PSNR and SSIM separately for combined tissue and the whole volume.
The proportion is undefined when no cells qualify.

## Scientific limitations

- Simulated MRI alone cannot establish performance on clinical patient scans
  or diagnostic usefulness.
- A discrete label represents only the dominant tissue in a voxel. It cannot
  describe all tissue mixtures near a boundary.
- An in-plane definition excludes contacts between slices. Non-interface
  tissue can still border other tissue classes.
- Runtime comparisons depend on hardware, software and timing procedures.

## Current status

Research in progress — Milestone 6 accepted. Milestone 7 descriptive analysis awaits researcher review.

The supervisor approved the foundation, [dataset validation](dataset_validation.md),
[anatomical regions](anatomical_regions.md) and Milestone 3B
[experimental protocol](experimental_protocol.md). All 13 dataset and
anatomical inspection figures have been reviewed. [Milestone 4A](filtering.md)
is complete. The supervisor approved the filtering implementation and
visually inspected and approved all five synthetic verification figures.

Shaibu Hassan approved the [Milestone 4B metrics](metrics.md) following
AI-assisted technical and mathematical review. He subsequently approved the
[controlled 5% pilot](pilot.md) after AI-assisted technical, mathematical
and visual review, including all six figures. His [Milestone 6 authorisation](full_experiment.md)
covers the predefined 35 cells, controlled timing, verification and
descriptive reporting. All five conditions retain the same settings
despite prior exposure to the pilot results. The [full run](experiment_log.md)
passed technical verification. The original pilot and all full-study
records remain separate.

Shaibu Hassan accepted Milestone 6 after AI-assisted technical,
mathematical and visual review of the full report and five figures.
[Milestone 7](results_analysis.md) describes that run, comparing each
score and region separately. The primary question concerns same-noise
changes in quality and boundary fidelity. Changes between two strengths
of the same method address RQ3 separately. No new experiments or formal
hypothesis decisions are authorised. The literature review continues.
See the [decision log](decision_log.md) for the scope of each approval.

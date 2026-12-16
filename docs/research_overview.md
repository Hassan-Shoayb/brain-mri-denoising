# Research overview

**Noise Reduction and Anatomical Detail Preservation in Brain MRI: A Comparative Evaluation of Classical Denoising Techniques**

**Researcher** — Shaibu Hassan

## Motivation and problem statement

A denoised image could resemble a reference more closely overall while losing
detail at a boundary between tissues. If two methods differ mainly near those
boundaries, a whole-image score alone may give an incomplete account of the
difference. This study asks whether changes in conventional image-quality
scores consistently agree with changes in anatomical detail preservation.

## Provisional objectives

1. Compare classical denoising methods on simulated T1-weighted brain MRI.
2. Examine whether improvements in image-quality scores coincide with smaller
   errors near anatomical boundaries.
3. Describe processing time and inspect where residual image errors occur.

## Provisional research questions

- How do the proposed methods compare in noise reduction and preservation of
  anatomical detail?
- When PSNR or SSIM improves, does error near tissue boundaries also decrease?
- How do the methods differ in processing time and the spatial distribution
  of residual errors?

## Approved dataset for Milestone 2

The approved source is McGill University's [BrainWeb Simulated Brain
Database](https://brainweb.bic.mni.mcgill.ca/). The selection covers
[T1-weighted simulations](https://brainweb.bic.mni.mcgill.ca/selection_normal.html)
of the original normal brain phantom under the ICBM protocol. The six
noise levels (0%, 1%, 3%, 5%, 7% and 9%) share 1 mm slices, 1 mm isotropic
spacing and 0% intensity non-uniformity.

The matching [discrete anatomical model](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html)
assigns one tissue label to each voxel. Its use in later evaluation remains
undecided. All six images represent the same underlying anatomy, so they
cannot be counted as six independent subjects. The approved scope excludes
other phantoms and MRI sequences.

## Proposed algorithms and evaluation

The candidate methods are Gaussian filtering, median filtering and non-local
means filtering.

| Evaluation measure or activity | Question it would address |
| --- | --- |
| Peak signal-to-noise ratio (PSNR) | How large is the overall intensity error relative to the signal range? |
| Structural similarity index (SSIM) | How similar is image structure to the reference? |
| Anatomical boundary-region error | How large are errors near tissue boundaries? |
| Processing time | How long does each method take under comparable conditions? |
| Visual error analysis | Where are differences from the reference visible? |

## Scientific limitations

- Simulated MRI alone cannot establish performance on clinical patient scans
  or diagnostic usefulness.
- A boundary-region error would depend on how boundaries and reference images
  are defined. Those choices remain unresolved.
- Runtime comparisons depend on hardware, software and timing procedures.

## Current status

Research in progress — project foundation established. Experimental evaluation pending.

The supervisor approved the software foundation. Milestone 2 covers only
[acquisition and technical validation](dataset_validation.md). The literature
review is ongoing. Algorithm parameters and metric definitions remain
provisional. See the [decision log](decision_log.md) for the scope of each
approval.

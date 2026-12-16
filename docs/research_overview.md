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

## Proposed dataset

The proposed source is McGill University's [BrainWeb Simulated Brain
Database](https://brainweb.bic.mni.mcgill.ca/). The initial focus is on
[simulated T1-weighted volumes](https://brainweb.bic.mni.mcgill.ca/selection_normal.html)
from the normal brain model. The corresponding
[anatomical model](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html)
provides tissue labels and tissue membership volumes. The choice of data and
how to use the model remain open. A T2-weighted extension would require a
separate decision.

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

The researcher has yet to approve the scientific design. No datasets have
been acquired or experiments run. See the [decision log](decision_log.md)
for the distinction between engineering choices and research proposals.

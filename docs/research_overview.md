# Research overview

**Noise Reduction and Grey–White Matter Boundary Preservation in Simulated Brain MRI: A Comparative Evaluation of Classical Denoising Methods**

**Researcher** — Shaibu Hassan

## Motivation and problem statement

A denoised image could resemble a reference more closely overall while losing
detail where grey matter (GM) meets white matter (WM). A whole-image score
may miss local differences at this interface. This study asks whether
changes in conventional image-quality scores consistently agree with
changes in GM–WM boundary preservation.

## Provisional objectives

1. Compare classical denoising methods on simulated T1-weighted brain MRI.
2. Examine whether improvements in image-quality scores coincide with smaller
   errors at GM–WM boundaries.
3. Describe processing time and inspect where residual image errors occur.

## Provisional research questions

- How do the proposed methods compare in noise reduction and preservation of
  the GM–WM boundary?
- When PSNR or SSIM improves, does error at the GM–WM boundary also decrease?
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

## Proposed algorithms and evaluation

The candidate methods are Gaussian filtering, median filtering and non-local
means filtering.

| Evaluation measure or activity | Question it would address |
| --- | --- |
| Peak signal-to-noise ratio (PSNR) | How large is the overall intensity error relative to the signal range? |
| Structural similarity index (SSIM) | How similar is image structure to the reference? |
| GM–WM boundary error | How large are errors at eligible GM–WM contacts? |
| Processing time | How long does each method take under comparable conditions? |
| Visual error analysis | Where are differences from the reference visible? |

## Scientific limitations

- Simulated MRI alone cannot establish performance on clinical patient scans
  or diagnostic usefulness.
- A discrete label represents only the dominant tissue in a voxel. It cannot
  describe all tissue mixtures near a boundary.
- An in-plane definition excludes contacts between slices. Non-interface
  tissue can still border other tissue classes.
- Runtime comparisons depend on hardware, software and timing procedures.

## Current status

Research in progress — project foundation established. Experimental evaluation pending.

The supervisor approved the software foundation and
[dataset validation](dataset_validation.md). All six dataset inspection
figures have been reviewed. Milestone 3A authorises anatomical region
construction, validation and inspection. The literature review continues.
Future metrics and their aggregation remain provisional. See the
[decision log](decision_log.md) for the scope of each approval.

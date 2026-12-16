# BrainWeb data guide

Use McGill University's [BrainWeb Simulated Brain Database](https://brainweb.bic.mni.mcgill.ca/)
for the original normal brain phantom. The six T1-weighted volumes represent
one simulated anatomy at different noise levels. No clinical patient scans
are involved.

## Approved selection

- [Normal brain MRI](https://brainweb.bic.mni.mcgill.ca/selection_normal.html)
  with the ICBM T1 protocol, 1 mm slices, 1 mm isotropic voxels, 0% intensity
  non-uniformity (RF) and noise levels of 0%, 1%, 3%, 5%, 7% and 9%.
- The matching 1 mm [discrete tissue model](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html).
  Choose the discrete file only. The fuzzy membership maps are outside this
  acquisition.
- Use MINC from BrainWeb directly. Do not substitute another phantom, MRI
  sequence or mirror.

## Acquisition and inspection

Review the current BrainWeb access and citation guidance and the
[validation procedure](../docs/dataset_validation.md). From the repository
root, install the locked environment and request the three pilot files.

```sh
uv sync --locked
uv run --locked python -m mri_denoising.brainweb pilot
```

Inspect the 0% and 5% T1 images and the discrete model. Check the manifest
and local figures for correct intensity scaling, tissue counts and physical
alignment. Matching array dimensions alone cannot establish alignment. Stop
and investigate any discrepancy before proceeding.

Only after the pilot passes, request the other four T1 volumes. The final
command verifies the local collection offline.

```sh
uv run --locked python -m mri_denoising.brainweb complete
uv run --locked python -m mri_denoising.brainweb verify
```

## Local files and provenance

| Path from the repository root | Purpose |
| --- | --- |
| `data/raw/brainweb/` | Preserve the original downloaded bytes unchanged. |
| `data/raw/brainweb/manifest.json` | Record file identities, sources, dates, acquisition settings, byte sizes, local SHA-256 checksums and validation details. |
| `results/figures/brainweb/` | Inspect local PNG figures. Use the MINC files for numerical work. |
| `data/processed/` | Reserved for future approved derivatives, kept separate from originals. |

BrainWeb notes that its simulations may change. Keep the manifest with the
files so that a later download can be compared with this copy. A locally
computed checksum identifies the bytes received. It does not certify their
origin or constitute a publisher checksum.

Keep volumes, archives, the local manifest and inspection figures out of
Git and public notebooks. Never store personal details, credentials or
temporary tokens in a manifest. Dataset publication requires separate
researcher approval and a review of applicable redistribution conditions.

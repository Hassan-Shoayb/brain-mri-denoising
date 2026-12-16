# BrainWeb acquisition and technical validation

**Milestone 2 · 16 December 2026 · Shaibu Hassan**

The local collection contains six simulated T1-weighted images and one discrete
tissue map of **one underlying anatomy**. All seven files passed the checks
below. These checks establish file integrity and spatial correspondence for
this collection. They do not measure denoising performance or establish
clinical validity. The literature review is ongoing.

## Source and access

Use the original normal phantom in McGill University's
[BrainWeb Simulated Brain Database](https://brainweb.bic.mni.mcgill.ca/).
The [normal MRI selector](https://brainweb.bic.mni.mcgill.ca/selection_normal.html)
provides precomputed magnitude images. The
[simulation settings](https://brainweb.bic.mni.mcgill.ca/brainweb/about_sbd.html)
specify the ICBM sequence template and white matter as the reference tissue
for nominal T1 noise. Select 1 mm slices, 1 mm isotropic voxels and 0%
intensity non-uniformity (RF). Only the noise setting varies. Use the
[original discrete anatomical model](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html)
at 1 mm. Exclude the separate 20-model collection, multiple sclerosis
phantoms, custom simulations and other modalities.

On the retrieval date, the [download form](https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?alias=phantom_1.0mm_normal_crisp&download=1)
accepted blank name, institution and email fields. The acquisition code
submits these fields empty. Review the current form before repeating the
download. If conditions change, stop and consult the researcher. Public
access to this repository does not grant permission to redistribute data.

BrainWeb requests acknowledgement of its [listed references](https://brainweb.bic.mni.mcgill.ca/#references).
Relevant bibliographic details from that list include the database description
by Cocosco et al. (*NeuroImage*, 5, S425, 1997), the phantom by Collins et al.
(*IEEE Transactions on Medical Imaging*, 17, 463–468, 1998), and simulator
descriptions by Kwan et al. (*VBC*, 1131, 135–140, 1996, and
*IEEE Transactions on Medical Imaging*, 18, 1085–1097, 1999). Consult the
publisher's list for the full citations when preparing a publication.

## Reproduce the collection

Run commands from a checkout with the original configuration. The default
test suite requires no data or internet after installation.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m mri_denoising.brainweb pilot
```

The pilot requests only the reference, the 5% image and the discrete model.
The downloader posts the selected aliases to BrainWeb's official download
form using MINC and gnuzip. It checks the response, original filename, size
limit, gzip signature, local baseline hash, gzip integrity, NetCDF content,
MINC metadata, scaling and grid. It checks the discrete tissue counts before
accepting the model. It retains the original compressed bytes in
`data/raw/brainweb/` and refuses to replace existing files.

**Pause for visual review.** Check the five pilot figures and manifest.
Verify that the overlays follow the anatomy in all three planes. Investigate
any discrepancy before continuing. The next command rechecks all three
pilot files before it can request the other four scans.

```sh
uv run --locked python -m mri_denoising.brainweb complete
uv run --locked python -m mri_denoising.brainweb verify
uv run --locked pytest -q tests/verify_brainweb.py
```

The last two commands are offline, read-only checks of the full collection.
The explicit test file is outside pytest's default filename pattern. Running
`complete` again with all seven files and their manifest present regenerates
the local figures without downloading files again.

### Expected archives and provenance

The original and local filenames are identical. Sizes refer to compressed
files retrieved on 16 December 2026 (UTC).

| Stage | Content | Original filename | Bytes |
| --- | --- | --- | ---: |
| Pilot | T1, 0% noise | `t1_icbm_normal_1mm_pn0_rf0.mnc.gz` | 8,385,523 |
| Pilot | T1, 5% noise | `t1_icbm_normal_1mm_pn5_rf0.mnc.gz` | 11,134,504 |
| Pilot | Discrete labels | `phantom_1.0mm_normal_crisp.mnc.gz` | 631,790 |
| Completion | T1, 1% noise | `t1_icbm_normal_1mm_pn1_rf0.mnc.gz` | 10,260,594 |
| Completion | T1, 3% noise | `t1_icbm_normal_1mm_pn3_rf0.mnc.gz` | 10,881,704 |
| Completion | T1, 7% noise | `t1_icbm_normal_1mm_pn7_rf0.mnc.gz` | 11,270,008 |
| Completion | T1, 9% noise | `t1_icbm_normal_1mm_pn9_rf0.mnc.gz` | 11,349,202 |

[The checksum baseline](../configs/brainweb_sha256.json) contains **locally
calculated SHA-256 values** for the seven archives. No publisher SHA-256
values were supplied on the pages reviewed. The local
`data/raw/brainweb/manifest.json` records acquisition settings, byte sizes,
dates, checksums, metadata, statistics and validation status. MRI-only
fields are null for the tissue model. Keep the manifest with the raw files.

If a hash differs, preserve the existing files, review the source selection
and check for a publisher revision or changed compression. Do not update the
baseline automatically. Restore missing provenance from a known backup or
reacquire into a fresh checkout. File modification dates cannot establish
retrieval dates.

## Reading the MINC volumes

The files use [MINC](https://brainweb.bic.mni.mcgill.ca/brainweb/about_data_formats.html)
version 1 in classic NetCDF containers. The loader decompresses into memory,
reads the variables with SciPy and uses
[NiBabel's MINC reader](https://nipy.org/nibabel/reference/nibabel.minc1.html)
to reconstruct the affine and real values.

```python
from mri_denoising import load_config
from mri_denoising.brainweb import filename
from mri_denoising.volumes import load_minc

folder = load_config().raw_data / "brainweb"
reference = load_minc(folder / filename(0))
model = load_minc(folder / filename(None), labels=True)
print(reference.data.shape, reference.affine)
print(model.data.dtype)
```

The MRI storage type is signed 16-bit integer with valid codes 0 through
4095. A code has meaning only with its slice's `image-min` and `image-max`.
For each stored value, the loader checks NiBabel's float64 result against
this independent calculation, using relative and absolute tolerances of
10⁻¹².

```text
real = image_min + (stored / 4095) × (image_max − image_min)
```

There is no independent min–max normalisation of the scans. The label model
has a single identity scale from 0 to 9. The loader checks that decoding
leaves the codes intact and returns the original unsigned 8-bit categories.

### Full-volume intensity checks

The following descriptive statistics include the background and use the
population standard deviation. Values are rounded for display. The local
manifest holds full precision. All seven volumes contained finite values
and no codes outside the specified ranges.

| T1 noise | Minimum | Maximum | Mean | Standard deviation |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 7.512 × 10⁻¹³ | 1196.647 | 261.836 | 279.788 |
| 1% | 0.003261 | 1210.576 | 264.663 | 277.285 |
| 3% | 0.006899 | 1289.392 | 272.090 | 271.466 |
| 5% | 0.008479 | 1342.079 | 280.226 | 266.044 |
| 7% | 0.053644 | 1376.552 | 288.854 | 261.212 |
| 9% | 0.032023 | 1434.463 | 297.887 | 257.065 |

## Physical grid and alignment

Every volume is three-dimensional with 181 × 217 × 181 voxels. The axes
in the files are `zspace, yspace, xspace`. The positive directions are
superior, anterior and right (SAR). The matrix below maps a zero-based
native array index `[i, j, k, 1]` to world coordinates `[x, y, z, 1]` in mm.

```text
 0   0   1    -90
 0   1   0   -126
 1   0   0    -72
 0   0   0      1
```

The first voxel centre is at (−90, −126, −72) mm. The last is at
(90, 90, 108) mm. The field of view including the full voxel widths is
181 × 217 × 181 mm. All steps are 1 mm. Because x and z have equal lengths,
an axis swap can leave the shape unchanged. The checks compare orientation
and all affine entries with the expected grid and with the reference
(absolute tolerance 10⁻⁶, zero relative tolerance). The seven observed
affines matched exactly.

The three inspected planes showed the grey and white matter labels following
the visible tissue regions, with no apparent systematic displacement. This
is a visual check of selected sections, not proof of every voxel's tissue
identity. No registration, interpolation, resampling or file conversion
was performed. Display code uses the affine to reorder axes losslessly in
memory. The original arrays and files retain their native order.

## Discrete tissue check

One voxel occupies 1 mm³, computed from the absolute determinant of the
affine's spatial block. Therefore the counts also equal the volumes in mm³.
The observed values match the [official table](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html)
for all ten classes.

| Code | Tissue | Observed voxels | Published mm³ |
| ---: | --- | ---: | ---: |
| 0 | Background | 3,001,960 | 3,001,960 |
| 1 | Cerebrospinal fluid | 371,945 | 371,945 |
| 2 | Grey matter | 902,912 | 902,912 |
| 3 | White matter | 674,777 | 674,777 |
| 4 | Fat | 146,514 | 146,514 |
| 5 | Muscle/Skin | 617,482 | 617,482 |
| 6 | Skin | 726,649 | 726,649 |
| 7 | Skull | 362,561 | 362,561 |
| 8 | Glial matter | 5,987 | 5,987 |
| 9 | Connective tissue | 298,350 | 298,350 |
| | **Total** | **7,109,137** | **7,109,137** |

## Local inspection figures and limitations

The six PNGs in `results/figures/brainweb/` show the reference views, pilot
pair, categorical labels, grey and white matter overlays, whole-volume
histograms and the six-condition series. The views intersect at world
(x, y, z) = (0, −18, 20) mm. The axial, coronal and sagittal slices have
native zero-based indices 92, 108 and 90 respectively. Left appears on
the viewer's left in the axial and coronal views. Anterior is on the
right in the sagittal view. Direction letters are shown on every panel.

All images in each comparison share a display range computed over the
volumes in that comparison. The histograms use 128 common bins and a
logarithmic count axis so sparse bins remain visible. Colours on the
overlay identify labels 2 and 3 at 50% opacity. These choices affect only
inspection figures.

The [BrainWeb FAQ](https://brainweb.bic.mni.mcgill.ca/brainweb/faq.html)
explains that the simulator used tissue mixtures. A discrete code records
only the dominant tissue in a voxel. The FAQ also describes inherited
artifacts above the head and around the nose. Structures above the head
are visible in this collection and were retained. No anatomical corrections
were attempted. The six noise conditions share one simulated anatomy and
cannot establish generalisation to clinical patients.

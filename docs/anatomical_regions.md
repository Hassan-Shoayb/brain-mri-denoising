# Grey–white matter evaluation regions

Milestone 3A defines **where** a later evaluation could take place. The
discrete BrainWeb labels determine membership. The verified 0% noise,
0% RF, 1 mm ICBM T1 reference is the backdrop for inspection only.
An MRI intensity cannot move a voxel into or out of a region.

## Geometry and inputs

Use the [verified original normal phantom](dataset_validation.md). The
offline command checks all seven compressed files against the existing
SHA-256 values. It decodes the reference and discrete model with the
existing MINC loader, checks the published tissue counts, and compares
both spatial grids with the expected grid and each other. The loaded
inputs are read-only.

The arrays have shape 181 × 217 × 181 in native `(zspace, yspace, xspace)`
order. The MINC dimension names and affine must agree. Increasing the
three indices moves superiorly, anteriorly and rightward (SAR). Only axis 0
changes world z. Matching shapes alone would miss a swap of the two
181-voxel axes.

For a zero-based native index `(k, r, c)`, the verified affine gives
`(x, y, z) = (c − 90, r − 126, k − 72)` mm. The software reads the actual
affine to locate each requested plane and rejects an off-grid coordinate.
It processes all 181 axial planes independently, preserving their order,
voxel size and origin. There is no registration, resampling, interpolation
or intensity normalisation.

## Exact definitions

Let $L(p)$ be the discrete label at voxel $p = (k, r, c)$. Let
$G = \{p : L(p)=2\}$ and $W = \{p : L(p)=3\}$. A pair $(g,w)$ is eligible
exactly when all of the following hold.

1. Both positions are in bounds, with $g$ in $G$ and $w$ in $W$.
2. They are in the same slice, $k_g = k_w$.
3. Their row and column distances satisfy $|r_g-r_w| + |c_g-c_w| = 1$.

This is four-connected adjacency. A voxel can touch the voxel immediately
above, below, left or right. A diagonal, a contact in a neighbouring slice
or a connection across an array edge is excluded. Contacts with background,
cerebrospinal fluid or any other class cannot create a GM–WM pair. A voxel
touching another class can still qualify through a separate direct GM–WM
contact.

Let $P$ be the set of eligible pairs, $T = G \cup W$ and $B$ the set of all
endpoints in $P$. The following seven arrays are Boolean and share the native
grid.

| Archive key | Set | Purpose |
| --- | --- | --- |
| `gm` | $G$ | Identify all grey matter voxels. |
| `wm` | $W$ | Identify all white matter voxels. |
| `combined` | $T$ | Provide a common tissue region excluding all other labels. |
| `boundary` | $B$ | Locate both sides of every direct GM–WM contact. |
| `gm_boundary` | $G \cap B$ | Identify the grey matter endpoints. |
| `wm_boundary` | $W \cap B$ | Identify the white matter endpoints. |
| `non_interface` | $T \setminus B$ | Identify GM and WM outside the defined in-plane contacts. |

A pair counts one contact. A boundary voxel counts one location, however
many contacts use it. For example, the row `3 2 3` contains two pairs and
three distinct endpoints. The centre voxel occurs in both pairs and once
in the boundary mask. The mask has no added width.

## Construction and independent verification

[The implementation](../src/mri_denoising/regions.py) compares neighbouring
columns, then neighbouring rows. Each comparison checks both tissue orders.
Cropped array views stop at the image edge. Each edge is visited once,
and Boolean union marks its two endpoints without double-counting.

A separate reference routine visits each grey matter voxel and checks all
four neighbours individually, with explicit bounds. On each plane it compares
the **entire set of endpoint coordinates** with the stored pairs. It checks
for duplicates before comparing sets. Matching counts alone could conceal a
missing pair and an incorrect replacement.

Validation also reconstructs the boundary from the pair list, verifies
the two tissue sides and checks that boundary and non-interface tissue are
disjoint and reconstruct the combined mask. The approved totals are 902,912
GM voxels, 674,777 WM voxels and 1,577,689 combined voxels. No boundary
count is prescribed. The opt-in integration test checks unchanged labels,
unit in-plane steps and exact repeatability of masks and pair order.

## Reproduce locally

From the existing checkout with the [approved files](../data/README.md)
already in place, use the locked CPU environment.

```sh
uv run --locked python -m mri_denoising.brainweb verify
uv run --locked python -m mri_denoising.anatomy
uv run --locked pytest -q tests/verify_brainweb.py tests/verify_regions.py
```

The commands make no dataset requests. Running the anatomy command again
regenerates the following ignored local files. The default suite
(`uv run --locked pytest -q`) uses synthetic inputs and needs no MRI files.

| Local path | Contents |
| --- | --- |
| `data/processed/regions/regions.npz` | Seven masks, `pairs`, native `affine` and dimension names in `dimensions`. |
| `results/tables/regions/summary.json` | Full-volume totals, slices containing each region, slices without a boundary and boundary percentage of combined tissue. |
| `results/tables/regions/slices.csv` | One row per plane with index, world z, total voxels, seven mask counts and unique pair count. Zero counts are retained. |
| `results/figures/regions/` | Seven inspection PNGs. Use the arrays for numerical work. |

The boundary percentage uses 100 times the number of distinct boundary
voxels divided by the combined voxel count. Pair counts never enter this
percentage. Each row of `pairs` contains two zero-based `(k, r, c)` indices,
GM first and WM second. Pairs are ordered by horizontal contacts then
vertical contacts, in ascending native index order of the lower-index
position in each direction. This preserves the original correspondence
without computing any contrast.

```python
import numpy as np

from mri_denoising import load_config

archive = load_config().processed_data / "regions" / "regions.npz"
with np.load(archive, allow_pickle=False) as saved:
    print(saved["boundary"].shape, saved["boundary"].dtype)
    print(saved["pairs"].shape)  # (number of contacts, 2 endpoints, 3 indices)
    print(saved["affine"])
```

## Reading the figures

Figures 1–4 show the tissue masks, boundary, T1 overlay and tissue partition
at z = 20 mm. Figure 5 magnifies a fixed 10 × 10 patch on that plane. It
contains horizontal and vertical contacts and shared endpoints. The voxel
centres span x = 43 through 52 mm and y = −57 through −48 mm, inclusive.
The native selection is `labels[92, 69:79, 133:143]`. The displayed boundary
comes from the full plane. No pair crosses this patch's perimeter in the
verified model. Lines join the two endpoints of each contact. This patch
illustrates the definition and does not limit the evaluation region.

Figure 6 plots counts for every plane against physical z. Figure 7 uses
z = −10, 20 and 50 mm, corresponding to indices 62, 92 and 122. In the
axial views, left (L) is on the viewer's left, right (R) on the right,
anterior (A) at the top and posterior (P) at the bottom. The pink overlay
uses 75% opacity and all T1 views share the original reference display
range. Categorical images use no smoothing.

## Limits of interpretation

- As described in the [BrainWeb FAQ](https://brainweb.bic.mni.mcgill.ca/brainweb/faq.html),
  the simulator uses tissue mixtures. A discrete label records only the
  dominant class. The mask cannot locate a continuous interface inside a voxel.
- This definition excludes through-plane contacts. A non-interface voxel
  can still touch the opposite tissue on another slice or a different
  tissue class in its own plane. Membership does not imply homogeneity.
- The six noise conditions share one anatomy. Slices and contacts from
  this phantom are not independent patients. These checks provide no
  evidence of clinical performance or denoising effectiveness.
- [Protocol revision 2](experimental_protocol.md) counts a shared endpoint
  once for voxel errors and once per distinct contact for pair errors.
  A slice with no contacts has undefined pair measurements and contributes
  zero pairs to the volume total. See the [synthetic checks](metrics.md).

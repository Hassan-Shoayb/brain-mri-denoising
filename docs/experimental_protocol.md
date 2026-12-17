# Experimental protocol

**Noise Reduction and Grey–White Matter Boundary Preservation in Simulated Brain MRI: A Comparative Evaluation of Classical Denoising Methods**

Shaibu Hassan · Revision 2 · 17 December 2026

**Revision 2 remains in force. Milestone 6 execution is authorised separately.**
The supervisor reviewed Milestone 3B, its matrix and configuration, and
the tagged fast NLM source. The supervisor approved the Milestone 4A
implementation and visually inspected and approved all five synthetic
figures. Shaibu Hassan approved Milestone 4B following AI-assisted
technical and mathematical review. He approved the [Milestone 5 pilot](pilot.md)
and authorised the [Milestone 6 execution procedure](full_experiment.md).
The separate permission leaves the historical pilot configuration and
the scientific definitions below unchanged.

[Revision 1](https://github.com/Hassan-Shoayb/brain-mri-denoising/blob/30e6865af85898dd4126f1eaed26b06b0d76db57/docs/experimental_protocol.md)
records the original proposal. Revision 2 retains the same 35 cells and
filter settings, resolves numerical and timing conventions, and adds a
descriptive discordance proportion. See the [design file](../configs/experiment.yaml)
and [decision log](decision_log.md). This plan has no external registration.

## Questions and hypotheses

| ID | Research question |
| --- | --- |
| RQ1 | How do Gaussian filtering, median filtering and non-local means compare in reconstruction quality across different MRI noise levels? |
| **RQ2 (primary)** | **Do improvements in PSNR and SSIM consistently correspond to improved grey–white matter boundary fidelity?** |
| RQ3 | How does filtering strength influence the relationship between noise reduction and boundary preservation? |

All three hypotheses are **untested**.

- **H1** — The relative effectiveness of denoising methods varies across noise levels.
- **H2** — Some filtering configurations improve conventional image-quality scores while increasing boundary contrast error.
- **H3** — Increasing smoothing strength can reduce non-interface reconstruction error while increasing boundary contrast error.

For RQ2, compare each quality score separately with the error in contrast
across adjacent grey matter (GM) and white matter (WM) voxels. A method
could shift both intensities equally and preserve their difference. Boundary
voxel error therefore provides complementary information.

## Data and separation of inputs

Use the [verified BrainWeb collection](dataset_validation.md) and
[archive checksums](../configs/brainweb_sha256.json). The original normal
phantom has T1-weighted ICBM magnitude MRI, 1 mm isotropic spacing, 1 mm
slices and 0% intensity non-uniformity. The 0% noise volume is the sole
reference $R$. Each noisy volume supplies both its unchanged control and
the input to all six filters. $D$ denotes the image being evaluated,
including the control when applicable.

- Keep all 181 native axial slices in `(zspace, yspace, xspace)` order,
  shape 181 × 217 × 181, positive directions superior, anterior and right.
  Check the affine as well as the shape. Axis 0 selects a 217 × 181 plane.
- A filter receives **only one complete noisy plane and its fixed parameters**.
  Process planes independently, including planes without eligible tissue.
  Reassemble in original order. Never supply the reference, its range, labels,
  masks, pairs, adjacent planes or another filter's output to a filter.
- Preserve decoded MINC float64 intensities and spatial geometry. No per-image
  min–max scaling, clipping, integer conversion, registration, resampling or
  new noise. Preserve inputs and the existing discrete 1 mm model unchanged.
- Use the reference and anatomical regions only at evaluation. BrainWeb's T1
  noise percentages describe the Gaussian component standard deviation relative
  to WM signal. The magnitude data have Rician characteristics in signal
  regions and Rayleigh characteristics in zero-signal background
  ([BrainWeb FAQ](https://brainweb.bic.mni.mcgill.ca/brainweb/faq.html),
  [simulation settings](https://brainweb.bic.mni.mcgill.ca/brainweb/about_sbd.html)).

## Design and identifiers

Each table entry is one full-volume evaluation. Its ID consists of `n`,
two digits for the noise percentage, a hyphen and the configuration code.
For example, `n05-N2` and its control `n05-U` share the same 5% input.
Each filter column uses the method's shared `fixed` settings plus its entry
in `variants`. U has no parameters. The table gives the starting order
for the benchmark shuffle described below.

| Noise | U | G1 | G2 | M1 | M2 | N1 | N2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | n01-U | n01-G1 | n01-G2 | n01-M1 | n01-M2 | n01-N1 | n01-N2 |
| 3% | n03-U | n03-G1 | n03-G2 | n03-M1 | n03-M2 | n03-N1 | n03-N2 |
| 5% | n05-U | n05-G1 | n05-G2 | n05-M1 | n05-M2 | n05-N1 | n05-N2 |
| 7% | n07-U | n07-G1 | n07-G2 | n07-M1 | n07-M2 | n07-N1 | n07-N2 |
| 9% | n09-U | n09-G1 | n09-G2 | n09-M1 | n09-M2 | n09-N1 | n09-N2 |

Five controls and 30 filtered cells give **35 evaluations**. The reference
has no evaluation row. Timing repetitions do not create additional cells.

### Predefined settings

These are researcher-selected settings fixed before performance evaluation.
They carry no claim of optimality, clinical recommendation or equal smoothing
strength across methods. Use the [locked environment](../uv.lock), including
SciPy 1.17.1, scikit-image 0.26.0 and NumPy 2.4.6.

| Codes | Operation on each 2D plane | Settings common to the method |
| --- | --- | --- |
| U | Unchanged noisy input | Identity, no filtering |
| G1, G2 | `scipy.ndimage.gaussian_filter` with `sigma=0.5` and `sigma=1.0` pixels respectively on both axes | `order=0`, `truncate=4.0`, `mode="reflect"`, default radius, float64 output |
| M1, M2 | `scipy.ndimage.median_filter` with square `size=(3, 3)` and `size=(5, 5)` respectively | Centred `origin=0`, `mode="reflect"`, float64 output |
| N1, N2 | `skimage.restoration.denoise_nl_means` with `h=20` and `h=40` native intensity units respectively | `patch_size=5`, `patch_distance=6` pixels, `fast_mode=True`, `sigma=0`, `preserve_range=True`, `channel_axis=None` |

Gaussian filtering weights nearby values by distance. Median filtering selects
the middle intensity in a neighbourhood. Non-local means (NLM) weights
candidate pixels by patch similarity. Higher `h` allows less similar patches
to contribute more. Here `sigma=0` disables the Gaussian noise variance
adjustment in NLM. The input still contains noise. This is standard fast NLM
applied to magnitude MRI, with no Rician correction.

**Edges.** SciPy's [Gaussian](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html)
and [median](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html)
`reflect` repeats the edge value (half-sample symmetry). For a row beginning
`a b c d` the sample immediately to its left is `a`. The
[NLM API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.denoise_nl_means)
has no mode argument. Its [fast 2D implementation](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_nl_means_denoising.pyx#L724-L795)
pads nine pixels per side internally using [NumPy reflect](https://numpy.org/doc/2.4/reference/generated/numpy.pad.html).
It mirrors around the edge pixel centre, placing `b` immediately to the left.
Keep these native conventions without additional padding. They can affect
comparisons near image edges.

**Approved NLM implementation.** Retain scikit-image 0.26.0 fast NLM with
`patch_size=5`. In the tagged fast kernel, the [cumulative sum](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_nl_means_denoising.pyx#L513-L524)
includes its current pixel. The [corner differences](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_nl_means_denoising.pyx#L352-L356)
at offsets −2 and +2 therefore appear to sum offsets −1 through +2 on
each axis (4 × 4 differences), with a nominal divisor of $25h^2$ for a
single channel. This interpretation of the source motivates the separate
[synthetic numerical checks](filtering.md). Neither the interpretation nor
those checks establish an upstream defect. Keep both approved strengths
and the original API parameters unchanged.

## Evaluation regions

Reuse the [approved regions and pairs](anatomical_regions.md) unchanged.
Let $V$ be the entire grid. A pair $(g,w)$ has GM first and WM second.
Its endpoints share an axial plane and differ by one row or one column,
excluding diagonals, wraparound and through-plane contacts.

| Set | Membership | Count | Role |
| --- | --- | ---: | --- |
| $G$ | GM, label 2 | 902,912 | Grey side |
| $W$ | WM, label 3 | 674,777 | White side |
| $T$ | Combined GM and WM, $G \cup W$ | 1,577,689 | Primary PSNR and SSIM centre region |
| $V$ | Full volume including background | 7,109,137 | Secondary PSNR and SSIM centre region |
| $B$ | Distinct endpoints of all pairs | 353,769 | Boundary intensity error |
| $I$ | Non-interface tissue, $T \setminus B$ | 1,223,920 | Remaining tissue intensity error |
| $P$ | Unique directly adjacent GM–WM pairs | 255,513 | Local contrast error and bias |

There are 144 slices with boundaries and 37 without. Count a voxel once
per voxel measure. Count each distinct contact once per pair measure.
For example, `WM GM WM` contains three boundary voxels and two contacts.
The shared GM intensity contributes to both contacts. Non-interface tissue
may still touch other classes or a through-plane boundary.

## Measurements

For each cell, pool all eligible elements over the complete volume. Empty
sets yield **NA** (undefined), never a zero error. Use the following
specifications for nonempty sets. All intensity differences are in native
decoded units. Retain full precision for analysis.

### Peak signal-to-noise ratio (PSNR)

Fix the data range once from the complete decoded reference, including
background, using $L=\max_{p\in V}R(p)-\min_{p\in V}R(p)$. Use this same
positive $L$ for every PSNR and SSIM, even on one slice or when $D$ exceeds
the reference range. Never infer it from a dtype, a tissue subset, rounded
summary values or an evaluated image. A nonpositive or nonfinite range
requires investigation before evaluation.

For $A=T$ (primary) or $A=V$ (secondary),

$$
\mathrm{MSE}_A=\frac{1}{|A|}\sum_{p\in A}(D(p)-R(p))^2,
\qquad
\mathrm{PSNR}_A=10\log_{10}\left(\frac{L^2}{\mathrm{MSE}_A}\right).
$$

Sum squared errors first, divide by the voxel count, then take the logarithm
once. Never average slice PSNRs. Exactly zero MSE gives positive infinity
(`+inf`) for a nonempty region. Higher PSNR in decibels (dB) means lower
squared error for fixed $L$. It does not localise error. The whole-volume
score includes background and other tissues. See the [standard PSNR formula](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/metrics/simple_metrics.py).

### Structural similarity (SSIM)

Use [`skimage.metrics.structural_similarity`](https://scikit-image.org/docs/0.26.x/api/skimage.metrics.html#skimage.metrics.structural_similarity)
on each **complete, unmasked** pair of original-size axial planes from $R$
and $D$. Specify `gaussian_weights=True`, `sigma=1.5` pixels, `win_size=None`,
`use_sample_covariance=False`, `K1=0.01`, `K2=0.03`, `data_range=L`,
`full=True` and `channel_axis=None`. Use the returned full map.
The [locked implementation](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/metrics/_structural_similarity.py#L172-L275)
uses Gaussian truncation 3.5, giving a radius of five and an effective
11 × 11 window. It uses reflected values at image edges when forming the
map. Exclude those five outer rows and columns on **each** side before pooling.

At centre $p$, let $E_p$ denote a local average with Gaussian weights
normalised to sum to one. For $X$ equal to $R$ or $D$, use population
moments $\mu_X=E_p[X]$, $v_X=E_p[X^2]-\mu_X^2$ and
$c_{RD}=E_p[RD]-\mu_R\mu_D$. With $C_1=(0.01L)^2$ and $C_2=(0.03L)^2$,

$$
S(p)=\frac{(2\mu_R\mu_D+C_1)(2c_{RD}+C_2)}
{(\mu_R^2+\mu_D^2+C_1)(v_R+v_D+C_2)},
\qquad
\mathrm{SSIM}_A=\frac{\sum_{p\in A\cap C} S(p)}{|A\cap C|}.
$$

$C$ contains all valid centres in all planes, zero-based rows 5–211 and
columns 5–175 inclusive (207 × 171 per plane). For tissue-centred SSIM
use $A=T$. For conventional whole-image SSIM use $A=V$. Apply membership
to the **centre** after forming the map. Never zero the surrounding image.
A GM centre may have WM or other tissue in its window. Pool centres directly,
so each slice contributes in proportion to its eligible centres. SSIM is
dimensionless, with identity at 1 and higher values indicating greater
local similarity.
Windows overlap and can mix tissues, so this score cannot isolate the interface.

### Voxel errors and pair contrasts

For boundary mean absolute error (MAE) use $A=B$, and for non-interface
MAE use $A=I$.

$$
\mathrm{MAE}_A=\frac{1}{|A|}\sum_{p\in A}|D(p)-R(p)|.
$$

Both mean absolute errors measure typical intensity mismatch in native
units. Lower is better. Neither indicates the direction of error or
directly measures the separation between tissues.

For every $(g,w)\in P$ preserve the **WM minus GM** direction. Define
$C_R(g,w)=R(w)-R(g)$, $C_D(g,w)=D(w)-D(g)$ and
$e(g,w)=C_D(g,w)-C_R(g,w)$. Contrast can be negative. Do not take the
absolute value of either contrast before subtraction.

$$
\mathrm{Boundary\ contrast\ error}=\frac{1}{|P|}\sum_{(g,w)\in P}|e(g,w)|,
\qquad
\mathrm{Signed\ bias}=\frac{1}{|P|}\sum_{(g,w)\in P}e(g,w).
$$

Both quantities have native intensity units. Smaller absolute contrast
error means closer agreement with reference differences. Residual noise
also contributes, so this cannot isolate blurring. Positive bias means
a larger mean signed WM–GM difference and negative bias a smaller one.
Opposing local errors can cancel to give zero bias. These are proposed
operational measures of fidelity at fixed contacts. They do not measure
anatomical displacement or establish diagnostic performance.

### CPU filtering time

The benchmark uses the existing Intel Mac, CPU only, Python
3.11.15, one execution worker and one numerical-library thread wherever
controllable. Construct the list of filtered IDs in row-major matrix order,
visiting noise levels 1%, 3%, 5%, 7% and 9% in that order. Within each row
use G1, G2, M1, M2, N1 and N2, omitting U. Shuffle this one-dimensional
list of 30 IDs once with a fresh NumPy `Generator` backed by `PCG64`
seeded with 42, using `Generator.shuffle` with no prior draws. Record the
exact realised execution order. Complete the warm-up and timed repetitions
for one ID before moving to the next.

For **each of the 30 filtered cells**, start from the same already decoded
input on each repetition. Plan one untimed full-volume warm-up and three
timed full-volume repetitions. Measure elapsed wall-clock seconds with a
monotonic high-resolution clock from the start of in-memory filtering
through availability of all 181 output planes, including the slice loop.
Exclude data loading, saving, plotting and metric computation. Load the YAML
and parse the configuration before starting the timer. The current
`filter_volume` call resolves its settings internally, so timing the entire
call would include setup. Keep all three durations and report their median,
the middle sorted value. Filtering time for U is NA.

Record CPU, core count, memory, operating system, Python and dependency
versions, actual worker and thread settings, power source and power mode,
system load and other relevant execution conditions. Record any library
whose thread count could not be controlled. Hold the environment and
execution settings fixed across methods. Time depends on that environment.
Repetitions measure timing variability and do not add anatomical observations.

## Aggregation and descriptive comparisons

1. **Retain all 35 cells**, including unchanged controls and unfavourable
   outcomes. Keep full-volume measurements and their denominators. Retain
   each slice's index, eligible counts and measurements for exploratory use.
   An empty slice contributes no elements to that particular volume total.
   Its measurement is NA even if another region on the slice is nonempty.
   Never drop a whole plane merely because it has no pairs.
2. For each of the 30 filtered cells, pair with U in the same noise row.
   For each measure $Q$, define $\Delta Q=Q_{\mathrm{filtered}}-Q_{\mathrm{U}}$.
   Apply this separately to PSNR, SSIM, boundary contrast error, boundary
   MAE and non-interface MAE. Match the same region on both sides. Report
   primary and secondary PSNR and SSIM separately. Report signed bias with
   its sign. A more positive bias need not mean better preservation.
3. Record **increase, tie or decrease** on each measure. Increases favour
   PSNR and SSIM. Decreases favour each absolute error. Retain the unrounded
   delta even for a numerical tie. For finite filtered and control values
   $a,b$, the approved numerical tie rule is
   $|a-b|\leq\max(10^{-12},10^{-12}\max(|a|,|b|))$.
   The absolute tolerance is in the measure's units and the relative
   tolerance is dimensionless. This symmetric rule handles values near zero
   and allows for floating-point roundoff at larger scales. It defines only
   numerical equality. Round only for display.
4. If either measurement is NA, both delta and direction are NA. Two
   infinite PSNRs (+∞ and +∞) tie with an arithmetic delta of NA.
   Filtered +∞ versus a finite control is an increase (delta +∞).
   A finite filtered value versus control +∞ is a decrease (delta −∞).
   Investigate unexpected nonfinite values or failed runs and retain their
   IDs and reasons. Never impute performance.
5. **RQ2** — Flag a potential quality–boundary trade-off when boundary
   contrast error increases and either primary PSNR or primary SSIM
   increases by the rule above. Record the two score directions separately,
   including when they disagree, and retain all other combinations and
   ties. Report the same comparisons separately for secondary scores.
   A missing direction cannot establish a trade-off for that score.
6. **RQ1 and RQ3** — Describe levels and paired changes by method and noise.
   At fixed noise compare G2 with G1, M2 with M1 and N2 with N1 to examine
   the effect of the larger parameter within each method. Inspect both
   non-interface MAE and boundary contrast error. Two predefined values
   cannot establish an optimum or a continuous response curve.

### Descriptive discordance proportion for RQ2

Report four proportions across the 30 filtered cells. Evaluate PSNR and
SSIM separately for the primary tissue region and again for the secondary
whole-volume region. Pair each cell with its own noise-level control and
apply the numerical direction rules above to both comparisons.

- **Denominator** — Count cells where the selected quality score increases
  and the boundary contrast error comparison is defined.
- **Numerator** — Of those cells, count how many also show an increase in
  boundary contrast error.
- **Proportion** — Divide the numerator by the denominator. Report NA when
  the denominator is zero.

A quality tie does not qualify as an increase. A boundary contrast error tie is
defined and can enter the denominator, but never the numerator. Keep both
counts, each cell's effect sizes (unrounded paired changes), all directions,
ties and missing measurements. This proportion describes how often a
quality gain accompanies a larger contrast error among eligible cells.
It does not express the magnitude of those changes.

### Limits of inference

This is a descriptive comparison of **one simulated anatomy** with one
available noisy input per level. Noise levels, slices, voxels, contacts
and overlapping windows are dependent observations of that anatomy.
There are no patient-level significance tests, population confidence
intervals or independent-subject inferences. The discrete model represents
dominant labels despite partial-volume mixtures. The in-plane definition
misses between-slice contacts. Conclusions cannot extend to clinical
populations from this design.

## Safeguards and software acceptance criteria

Work beyond Milestone 6 requires separate authorisation after review. The restricted pilot checks integration, numerical stability,
spatial integrity and reproducibility. Never use it to tune strengths, select
favourable cells or exclude poor results. Record the Git revision, exact
configuration, input checksums and environment for each authorised run.
Keep the [experiment log](experiment_log.md) for actual authorised runs.

For any amendment, preserve this revision in Git, date the change, record
the original and proposed rule, rationale, affected IDs, prior exposure to
results and implications in the [decision log](decision_log.md). Update both
specifications together and obtain review before the affected analysis.
Record deviations and their handling alongside the affected run.

The [Milestone 4A filtering checks](filtering.md) and [Milestone 4B metric
checks](metrics.md) use synthetic inputs to verify the criteria below.
These checks provide no evidence of denoising performance on BrainWeb.

| Check | Required outcome |
| --- | --- |
| Identity on a nonconstant reference | For each measure with eligible elements, expect zero absolute error, zero MSE, infinite PSNR, SSIM 1, zero contrast error and zero bias. |
| Constant added to all intensities | Every pair contrast is unchanged, even when voxel errors are nonzero. |
| Positive reference contrast $c$ reduced by $d$ with $0<d<c$ | The affected pair has signed error $-d$ and absolute error $d$. A uniform reduction produces bias $-d$. |
| Reversal from $c>0$ to $-c$ | Signed difference $-2c$ and absolute difference $2c$ detect reversal. |
| Empty masks, valid-centre sets or pair lists | Record NA. Preserve other regions and their own denominators. |
| Hand-derived synthetic cases | Match analytical values, including shared endpoints, unequal slice counts, perimeter exclusion, tie handling and pooled calculations. |
| Slice isolation and reproducibility | Changing one input plane affects no other output plane. Repeating fixed inputs and settings reproduces output and leaves all inputs unchanged. |
| Information separation | Verify filter arguments and data access exclude reference information, anatomical labels, masks and pairs. |
| Design coverage | Each planned ID occurs once in the matrix, with exactly one U per nonzero noise level and no 0% cell. |

## Scientific and software basis

The papers below establish background and method origins. The linked
software documentation and tagged source above specify library behaviour.
The six strengths, tissue-centred aggregation, anatomical error definitions
and trade-off rule are study choices. They have no established clinical
cutoffs in this protocol. The wider literature review continues.

- Kwan, Evans and Pike (1999). [MRI simulation-based evaluation of image-processing and classification methods](https://doi.org/10.1109/42.816072). *IEEE Transactions on Medical Imaging*, 18, 1085–1097.
- Gudbjartsson and Patz (1995). [The Rician distribution of noisy MRI data](https://doi.org/10.1002/mrm.1910340618). *Magnetic Resonance in Medicine*, 34, 910–914.
- Buades, Coll and Morel (2005). [A non-local algorithm for image denoising](https://doi.org/10.1109/CVPR.2005.38). *CVPR*, vol. 2, 60–65.
- Wang, Bovik, Sheikh and Simoncelli (2004). [Image quality assessment: From error visibility to structural similarity](https://doi.org/10.1109/TIP.2003.819861). *IEEE Transactions on Image Processing*, 13, 600–612.

The design sets no threshold for declaring a hypothesis confirmed.
See the [experiment log](experiment_log.md) for actual execution records.

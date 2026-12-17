# Evaluation metrics and independent mathematical verification

**Milestone 4B · 17 December 2026 · Shaibu Hassan**

[Protocol revision 2](experimental_protocol.md) defines the measurements.
All numerical observations below use constructed arrays or hand-set
scores. Shaibu Hassan approved this implementation following AI-assisted
technical and mathematical review. The [configuration](../configs/experiment.yaml)
retains the [5% pilot](pilot.md) gate. The [full experiment](full_experiment.md)
requires a separate permission file and uses the same metric definitions.

## Reproduce the checks

Use the [locked environment](../README.md#install-the-foundation) from the
repository root. These commands require no dataset.

```sh
uv run --locked pytest -q tests/test_metrics.py tests/test_metric_validation.py tests/test_ssim.py tests/test_comparisons.py
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Here is a complete synthetic example. Adding 25 to all intensities moves the
two sides of every contact equally, leaving their difference unchanged.

```python
import numpy as np
from mri_denoising.metrics import Evaluation

reference = np.arange(225, dtype=np.float64).reshape(1, 15, 15)
labels = np.zeros(reference.shape, dtype=np.uint8)
labels[0, 7, 6:9] = [3, 2, 3]
labels[0, 9, 9] = 2
context = Evaluation(reference, labels)
result = context.measure(reference + 25)
assert result.data_range == 224
assert result.volume.primary.mse == 625
assert result.volume.boundary_mae == 25
assert result.volume.boundary_contrast_error == 0
```

## Inputs and reuse

1. Establish geometry separately. A future MRI caller must check source
   identity, checksums, native orientation, affine, spacing and shape as in
   [dataset validation](dataset_validation.md) and use
   [`validate_grid`](../src/mri_denoising/volumes.py). Matching shapes alone
   cannot establish physical alignment. The numerical code has no file
   loader and cannot verify the origin of a supplied array.
2. Construct one [`Evaluation`](../src/mri_denoising/metrics.py) per study.
   Use nonempty finite `float64` volumes in native `(z, y, x)` order. The
   full reference $R$ determines $L=\max R-\min R$, including background.
   The range must be finite and positive. Keep this same context across
   every slice, region, control and setting. Evaluated values may exceed
   either reference extreme. No clipping, scaling or normalisation occurs.
3. Supply matching integer labels and optionally the existing `Regions`
   object. If omitted, the [region utilities](../src/mri_denoising/regions.py)
   construct it from the labels. The context checks the Boolean masks and
   independently verifies the complete set of contacts once. Each integer
   coordinate pair has shape `(2, 3)`, GM first and WM second. Both endpoints
   must be in bounds and share a row or column at distance one on the same
   plane. Missing, reversed, duplicated or diagonal contacts fail validation.
4. The context keeps private read-only copies of the reference, required
   masks and contacts grouped by slice. This uses extra memory and prevents
   subsequent caller edits from changing the validated study. Each
   `measure(D)` checks the evaluated volume once and processes one axial
   plane at a time. Input arrays and their write permissions are preserved.

## What each measurement counts

Let $T$ contain all GM and WM voxels and $V$ the full volume. For $A=T$
(primary) or $A=V$ (secondary), let $d(p)=D(p)-R(p)$. The boundary $B$
contains distinct endpoints of the [approved contacts](anatomical_regions.md).
The non-interface tissue is $I=T\setminus B$. For each unique pair $(g,w)$,
use the **signed** change in WM minus GM contrast

$$
e(g,w)=[D(w)-D(g)]-[R(w)-R(g)].
$$

Keep negative contrasts. Taking absolute values before subtraction would
hide a reversal. In the table, “mean” always uses the corresponding count.

| Measurement | Calculation and eligibility | Units and interpretation |
| --- | --- | --- |
| MSE | Mean of $d^2$ over unique voxels in $A$ | Squared intensity units. Lower means less squared error. |
| PSNR | $10\log_{10}(L^2/\mathrm{MSE})$ after pooling | Decibels. Higher means smaller MSE at fixed $L$. |
| SSIM | Mean of the local map at complete window centres in $A$ | Dimensionless. Higher indicates closer local similarity. Identity gives 1. |
| Boundary MAE | Mean absolute $d$ over $B$ | Native intensity units. Lower means less mismatch at interface voxels. |
| Non-interface MAE | Mean absolute $d$ over $I$ | Native intensity units. Lower means less mismatch in the remaining tissue. |
| Boundary contrast error | Mean absolute $e$ over unique pairs | Native intensity units. Lower means closer agreement with reference contrasts. |
| Signed contrast bias | Mean $e$ over those pairs | Native intensity units. Positive means a larger mean WM minus GM difference, negative a smaller one. Local errors may cancel. |

Each `result.slices` entry retains the zero-based index, counts, sums and
measurements. `result.volume` combines squared errors, similarities,
absolute voxel errors, absolute contrast errors and signed contrast errors
with their own denominators. It adds the slice sums before dividing.
A shared voxel counts once in $B$ and once in each distinct pair that
contains it. Neither PSNR nor any other primary result is an unweighted
average of slice scores.

An empty set contributes zero elements and an empty sum. Its mean is
undefined (NA). Keep other measurements on that slice. A nonempty set with
exactly zero MSE has PSNR $+\infty$. The implementation uses separate
logarithms if the intermediate PSNR ratio would overflow or underflow.
It raises an error for invalid ranges, nonfinite images, unrepresentable
squared errors or invalid library outputs.

## SSIM windows and independent calculation

The [locked scikit-image 0.26.0 implementation](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/metrics/_structural_similarity.py#L172-L275)
receives each complete pair of unmasked axial images. Its
[API](https://scikit-image.org/docs/0.26.x/api/skimage.metrics.html#skimage.metrics.structural_similarity)
uses `gaussian_weights=True`, `sigma=1.5`, `win_size=None`,
`use_sample_covariance=False`, `K1=0.01`, `K2=0.03`, `data_range=L`,
`full=True` and `channel_axis=None` in this protocol. The derived 11 × 11
window needs five pixels on each side. Discard the outer five rows and
columns on every edge of the map. Select centres in $T$ only **after**
computing the full map. Neighbours outside $T$ can still affect a tissue
centre. A plane smaller than 11 along either axis has no valid SSIM
centres. Its other measurements remain available.

The whole-image count follows from dimensions alone. A 217 × 181 plane
has $(217-10)(181-10)=35{,}397$ valid centres. Across 181 planes this is
$6{,}406{,}857$. The test uses integer dimensions only.

[Test H](../tests/test_ssim.py) independently samples a 2D Gaussian on
offsets −5 through +5 and divides by its weight sum. It calculates weighted
means, variances of centred values and covariance directly, following
[Wang et al. (2004), equations 13–17](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf).
With $C_1=(0.01L)^2$ and $C_2=(0.03L)^2$ the local value is

$$
S=\frac{(2\mu_R\mu_D+C_1)(2\operatorname{cov}(R,D)+C_2)}
{(\mu_R^2+\mu_D^2+C_1)(v_R+v_D+C_2)}.
$$

For $R(y,x)=10y+x$ on a 15 × 17 plane, $L=156$. Only the centre
$(7,8)$ is labelled GM. Adding 40 only to the background neighbour
$(7,9)$ gives a tissue-centred SSIM below one despite identical centre
intensities. The direct calculation gives **0.848323444394912** and the
map gives **0.8483234443949137**. The cropped mean over 35 centres and
the library scalar both give **0.9282221090373609**. A separate two-plane
check with one and three tissue centres gives **0.7936494912698386**
when pooled. Equal slice weighting would give 0.8624329941798925.

## Synthetic mathematical checks

The [array tests](../tests/test_metrics.py) and
[record tests](../tests/test_comparisons.py) compare the implementation
with the following independent expectations. The last digits of floating-point
calculations can vary with arithmetic order. The differences shown here are
within $10^{-12}$ in absolute value.

| Case | Analytical expectation | Observed |
| --- | --- | --- |
| A. Identity | MSE and all absolute errors and bias 0, PSNR +∞, SSIM 1 | All zero as specified, both PSNRs +∞ and both SSIMs 1 |
| B. Uniform offset $k$ | MSE $k^2$, both MAEs equal the magnitude of $k$, contrast error and bias 0 | For +25 and −17, MSE 625 and 289, both MAEs 25 and 17 respectively, both pair measures 0 |
| C. Three voxels | PSNR gain 3.6991128507179405 dB and contrast error increase 40 | Gain 3.69911285071794 dB and increase 40, potential trade-off flagged |
| D. Reduced contrast | +200 to +140 gives error 60 and bias −60 | 60 and −60 |
| E. Reversal | +200 to −200 gives error 400 and bias −400 | 400 and −400. The separate −200 to −150 case gave error 50 and bias +50. |
| F. Unequal counts | One error of 1 and three of 3 give pooled MSE $(1+27)/4=7$. For $L=10$, PSNR ≈ 11.54901959985743 dB | Sum 28, count 4, MSE 7 and PSNR 11.549019599857433 dB. Equal slice weighting would incorrectly give MSE 5. |
| G. Empty sets | NA only for the affected measure | All-background tissue and pair measurements NA, whole-image MSE 4 and 25 valid SSIM centres. A tissue-only slice retained MAE 9 with no pairs. |
| H. SSIM | Direct local formula 0.848323444394912 and whole-plane scalar 0.9282221090373609 | 0.8483234443949137 and 0.9282221090373609. Both analytical geometry counts matched. |
| I. Directions | Symmetric ties, opposite directions outside tolerance, explicit infinity and NA rules | All finite, reversed, infinite and missing cases matched the rules below. |
| J. Discordance | Two worsening errors among six eligible gains, one error tie included | 2/6 = 1/3 independently for both scores in both regions. Tied-only columns returned 0/0 with proportion NA. |

### Why case C gives a potential trade-off

In a 15 × 15 plane, put WM, GM, WM at row 7, columns 6 through 8
(zero-based). All other labels are background and all other intensities
are 500. The reference values are 700, 500, 700, so $L=200$. Both contacts
have reference contrast +200. The two input arrays are hand-set. Matrix
IDs in this test exercise matching only. No filter created either array.

| Quantity | Expected control | Observed control | Expected evaluated | Observed evaluated |
| --- | ---: | ---: | ---: | ---: |
| Three intensities | 750, 550, 750 | 750, 550, 750 | 660, 500, 740 | 660, 500, 740 |
| Tissue MSE | 2,500 | 2,500 | 3,200 / 3 | 1,066.6666666666667 |
| Tissue PSNR (dB) | 12.041199826559248 | 12.041199826559248 | 15.740312677277188 | 15.740312677277188 |
| Boundary MAE | 50 | 50 | 80 / 3 | 26.666666666666668 |
| Boundary contrast error | 0 | 0 | 40 | 40 |
| Signed bias | 0 | 0 | 0 | 0 |

The control shifts all three voxels equally. The evaluated contrasts are
+160 and +240, so the two **signed** errors are −40 and +40. Their mean
is zero even though the mean of their magnitudes is 40. The shared GM
voxel counts once among three boundary voxels and participates in both
pairs. There is no non-interface voxel. Its MAE is NA.

## Paired comparisons and reporting

[`Measurements.to_record`](../src/mri_denoising/metrics.py) attaches a
[design ID](../configs/experiment.yaml) to pooled values, the reference
range, method and noise level. Keep the original measurements for the
slice summaries and denominators. Hand-set synthetic records may omit
the range consistently. [Comparison functions](../src/mri_denoising/comparisons.py)
reject mixed reference ranges, mismatched IDs, missing counterparts,
duplicate cells and ambiguous controls.

- `compare_controls` subtracts U at the same noise level from each filtered
  value. It keeps the two source records, unrounded changes and directions
  for primary and secondary PSNR and SSIM, both MAEs and contrast error.
  Signed bias remains a signed measurement. `compare_strengths` pairs
  G2 − G1, M2 − M1 and N2 − N1 within each noise level for RQ3.
  All 35 synthetic IDs gave 30 control comparisons and 15 strength
  comparisons. The matrix and approved filter settings are unchanged.
- For finite $a,b$, a tie means
  $|a-b|\leq\max(10^{-12},10^{-12}\max(|a|,|b|))$ before rounding.
  Preserve $a-b$ even for a tie. Against zero, $10^{-12}$ tied and the
  next representable larger number increased. Against $10^6$, adding
  $5\times10^{-7}$ tied and adding $2\times10^{-6}$ increased. Swapping
  operands preserved ties and reversed increases. This rule concerns
  numerical equality only.
- Two positive infinite PSNRs tie with delta NA. Positive infinity versus
  finite gives an increase with delta +∞. Reversing the order gives a
  decrease with delta −∞. Any missing operand yields NA for both fields.
  Unexpected nonfinite inputs raise errors.
- `trade_off(region, score)` flags two increases, one in the chosen quality
  score and one in boundary contrast error. If either direction is missing,
  the flag is NA. Tests retain all 16 combinations of the four directions.
- `discordance` counts these flags among **quality increases with a defined
  contrast error comparison**. Evaluate primary and secondary PSNR and
  SSIM separately. Case J uses a quality change from 0.4 to 0.5 and
  contrast error changes from 2 to 3, 4, $2+10^{-13}$, 1, 0 and 0.5.
  The error tie enters the denominator. A quality tie, decline, missing
  score and gain with missing error are excluded from the denominator
  and retained in the comparison records. A zero denominator gives NA.
- In memory, `None` represents NA. `results_json` returns strict JSON text,
  encoding undefined values as `"NA"` and infinite values as `"+inf"` or
  `"-inf"`. It rejects NaN and writes no files. Read those tokens explicitly
  when consuming the text.

[Validation tests](../tests/test_metric_validation.py) also exercise invalid
shapes, precision, labels, masks, contacts, numerical limits, configuration
drift, input immutability and repeatability.

## Interpretation limits

Residual noise can change the measured contrast. The absolute error cannot
isolate blurring, and a near-zero signed bias can hide opposing local errors.
Discrete labels simplify tissue mixtures. In-plane contacts omit neighbours
on adjacent slices. SSIM windows overlap and may include several tissues.
Whole-image scores include background. The design has one underlying
phantom. Slices, voxels and contacts cannot support independent-subject
inference. These checks verify arithmetic only. All research hypotheses
remain untested.

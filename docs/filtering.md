# Filtering and synthetic verification

**Milestone 4A · 17 December 2026 · Shaibu Hassan**

The supervisor approved [protocol revision 2](experimental_protocol.md).
This milestone implements seven configurations and checks their numerical
behaviour on constructed arrays. Milestone 4A used no BrainWeb filtering,
research measurements or timing runs. See the [Milestone 5 guide](pilot.md)
for the subsequent limited pilot authorisation. All three hypotheses remain
untested.

## Reproduce the checks

From the repository root, use the existing Python 3.11.15 environment with
NumPy 2.4.6, SciPy 1.17.1 and scikit-image 0.26.0. None of these commands
requires the dataset.

```sh
uv run --locked pytest -q
uv run --locked python -m mri_denoising.nlm_checks
uv run --locked python -m mri_denoising.filter_figures
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The second command prints the twelve synthetic centre readings below.
The third regenerates five local PNGs in `results/figures/filters/`.
They show an impulse, isolated extremes, a step, NLM diagnostic inputs and
responses, and a change to one axial plane. Git ignores the images.

## Interface and safeguards

```python
import numpy as np
from mri_denoising.filters import filter_slice, filter_volume

plane = np.zeros((21, 29), dtype=np.float64)
plane[10, 14] = 1000
response = filter_slice(plane, "G1")
stack = np.stack([plane, plane * 0.5, np.zeros_like(plane)])
outputs = filter_volume(stack, "M1")
```

[Configuration loading](../src/mri_denoising/filter_config.py) reads the
`methods` section of [experiment.yaml](../configs/experiment.yaml). Each
selection combines its shared `fixed` arguments with the relevant `variants`
entry. Validation rejects duplicate keys, unexpected methods or arguments,
changed fixed options, invalid strengths and malformed neighbourhoods.
[Configuration tests](../tests/test_filter_config.py) check the precise
approved strengths and all 35 planned IDs. Run them after any edit. A
positive, increasing pair of strengths alone does not establish approval.

[The filtering interface](../src/mri_denoising/filters.py) accepts an array
and a short code such as `G1`. A matrix ID such as `n05-G1` describes an
evaluation and is invalid as a filter code. The public calls expose no
overrides or arguments for labels, masks, reference information or pairs.

- Supply an unmasked, nonempty NumPy float64 array with finite intensities.
  Reject lower precision, integer labels and Boolean masks at the interface.
  The caller is responsible for provenance. Values alone cannot distinguish
  two float64 images or recover an affine.
- `filter_slice` accepts one 2D plane. `filter_volume` requires native
  `(z, y, x)` order and processes each plane independently along axis 0.
  Any future MRI caller must first verify the [physical grid](dataset_validation.md).
  There is no axis transformation, interpolation or between-plane context.
- Each library receives a private contiguous copy of one plane. No writable
  memory is shared with the original input. Output checks require the same
  plane shape, finite float64 values and the input intensity bounds within
  roundoff. The guard allows $10^{-12}\max(1,|\min X|,|\max X|)$ for plane
  $X$. No clipping or rescaling occurs. The guard alone cannot detect all
  within-range transformations, so tests also check known responses.
- The fast NLM routine squeezes singleton axes. For a one-row or one-column
  synthetic input, restore only the singleton dimensions it removed. Reject
  other shape changes.

## Approved operations

| Code | What happens on each plane |
| --- | --- |
| U | Copy every intensity unchanged. |
| G1, G2 | Take a Gaussian-weighted local average, with standard deviation 0.5 or 1.0 pixels. Use order 0, truncation 4.0 and default radii 2 or 4 respectively. |
| M1, M2 | Select the middle of the sorted values in a centred 3 × 3 or 5 × 5 square, with origin 0. |
| N1, N2 | Average candidate values using neighbourhood similarity. Use `h=20` or `h=40` in native intensity units, `patch_size=5`, `patch_distance=6`, `fast_mode=True`, `sigma=0`, `preserve_range=True` and `channel_axis=None`. |

SciPy [Gaussian](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html)
and [median](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html)
`reflect` repeats the edge pixel. For a row beginning `a b c` the sample
just outside the left edge is `a`. Fast NLM internally uses
[NumPy reflection](https://numpy.org/doc/2.4/reference/generated/numpy.pad.html),
giving `b` there. No extra padding is applied by the project. NLM's zero
`sigma` disables Gaussian noise-variance subtraction. This is the standard
fast implementation without a Rician correction.

## Independent checks of known inputs

[The filter tests](../tests/test_filters.py) use zero and constant fields,
impulses, horizontal and vertical steps, a ramp, a checkerboard, repeated
shapes and synthetic noise from a local generator seeded with 42.

- For an interior impulse of 1,000, independently sample
  $\exp(-(x^2+y^2)/(2\sigma^2))$ on each square support, divide by the
  sum and multiply by 1,000. Both complete responses matched with relative
  tolerance $10^{-13}$ and zero absolute tolerance. Centre intensities
  were 618.693507 (G1) and 159.155892 (G2). At a corner, reflection places
  the impulse at four positions in the extended grid. Their summed kernel
  weights correctly predicted the corner response.
- For the numbers 1 through 9 in a 3 × 3 square surrounded by zeros, M1
  returned 5 at the centre and M2 returned 0 because its larger square
  adds sixteen zeros. At the top-left corner of the ramp $10r+c$, the
  reflected indices on each axis are `[0,0,1]` or `[1,0,0,1,2]`. The
  middle values were 1 and 10, as counted by hand. Both filters replaced
  an isolated 12,000 with the surrounding 600.5.
- The constant checks include 0, −370.5 and 1,200.25. A relative tolerance
  of $10^{-12}$ allows roundoff from hundreds of weighted additions and
  division in float64. Zero must remain exactly zero. Doubling an N1 input
  and using N2 doubles the response within tolerance, as expected when
  intensity and `h` scale together.
- For every code, the six-plane synthetic output exactly matched stacking
  separate calls in order. Repetition gave identical arrays. Replacing
  plane 2 changed its output and left all five others identical. Tests
  also inspect the actual library arguments and check unchanged inputs.

## Fast NLM investigation

### What the source suggests

The [0.26.0 wrapper](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/non_local_means.py#L152-L171)
selects the fast 2D kernel. Its [cumulative sum](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_nl_means_denoising.pyx#L513-L524)
includes the current sample. Subtracting [corners at −2 and +2](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_nl_means_denoising.pyx#L352-L356)
therefore suggests offsets −1, 0, +1 and +2 on both axes. The
[fast loop](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_nl_means_denoising.pyx#L715-L795)
still divides the single-channel squared-difference sum by $25h^2$ and
excludes distances strictly above 5. This motivates two distinct checks
of which samples contribute and how the sum is scaled.

### Assumptions checked independently

All [probes](../src/mri_denoising/nlm_checks.py) start from a fresh 41 × 41
zero array. Coordinates are zero-based (row, column). The output of interest
is (20, 20). Candidate centres span rows and columns 14 through 26. The
13 × 13 square contains 169 candidates including the centre. Neither
proposed support reaches the image edge here, even with a six-pixel shift.
The kernel's nine-pixel reflection padding therefore cannot explain a
directional difference in this probe.

The kernel adds contributions to both endpoints of each shift. Same-column
terms use half weights twice, including the self contribution. For these
inputs the effective self-weight is one copy of $w(0)$, where $w(d)$ is
the library's [approximation to the exponential](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/_shared/fast_exp.h#L8-L42)
at $-d$. In particular, $w(0)$ is about 0.971008, $w(0.04)$ about 0.942154
and $w(4)$ about 0.018301. Using an exact exponential or assuming unit
self-weight would change the predictions.

[The independent tests](../tests/test_nlm_checks.py) reconstruct these three
binary64 weights and count affected candidates geometrically. They predict
only the centre of these sparse fixtures. The project has one NLM filter.

### Predictions and observations

| Probe | Nonzero pixels | Predicted centre behaviour | N1 observed | N2 observed |
| --- | --- | --- | ---: | ---: |
| Left | $h$ at (20,14), $12h$ at (20,12) | Positive | 0.11498832691038641 | 0.22997665382077281 |
| Right | $h$ at (20,26), $12h$ at (20,28) | Zero | 0 | 0 |
| Up | $h$ at (14,20), $12h$ at (12,20) | Positive | 0.11498832691038641 | 0.22997665382077281 |
| Down | $h$ at (26,20), $12h$ at (28,20) | Zero | 0 | 0 |
| Single $10h$ | (20,26) | Distance 4, included | 0.023974353318167742 | 0.047948706636335485 |
| Single $12h$ | (20,26) | Distance 5.76, excluded | 0 | 0 |

**Direction.** The $12h$ marker is outside the candidate square. It can affect
a patch weight without contributing its own intensity. A centred 5 × 5
support would include the marker in the candidate patch in all four
orientations, predicting zero every time. With offsets −1 through +2,
left and up exclude the marker. Eight candidate patches see $h$ and the
other 161 see only zeros. The predicted centre is

$$
\frac{h\,w(0.04)}{161\,w(0)+8\,w(0.04)}.
$$

Right and down include the marker. The only nonzero candidate then has
distance $(1+144)/25=5.8$, above the cutoff. All four orientations matched
the asymmetric prediction. A further 48 nonzero marker offsets in a 7 × 7
grid per strength checked the nearby support, including corners. Across
both strengths all 96 responses agreed with offsets −1 through +2.

**Scale.** For the isolated $10h$ candidate, twelve patches see the spike
and 157 see zeros. The prediction is

$$
\frac{10h\,w(4)}{157\,w(0)+12\,w(4)}.
$$

All positive centre predictions matched within relative tolerance
$10^{-12}$ and absolute tolerance $10^{-14}$. Predicted zeros were exact.
The two inclusion decisions alone constrain the coefficient multiplying
$h^2$ to $[20,28.8)$. They rule out 16 but do not uniquely identify 25.
The full weighted values and source support 25. In an additional cutoff
check, placing $10h$ at (20,26) and $5h$ at (20,27) gave a positive
response at distance 5. Replacing the second value with $6h$ gave zero
at distance 5.44.

These tests establish behaviour on the specified synthetic inputs and
locked build. They do not establish an upstream defect, quantify any
effect in MRI or justify changing parameters. Keep `patch_size=5` and the
approved strengths. Recheck the diagnostics before adopting a different
library version.

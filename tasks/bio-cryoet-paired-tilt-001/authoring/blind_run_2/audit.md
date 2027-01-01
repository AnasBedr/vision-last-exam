# Independent blind near-normal paired tilt audit

Started approximately 15:31:33 UTC on 2027-01-01. Used only the supplied instruction and seven PNGs in the isolated wrapper workspace. No other workspace, prior artifacts, ground truth, external data, or other solver was accessed. The model identifier is not exposed. An initial valid answer was written at 15:34:40 UTC; subsequent fits continued to test its robustness.

## Method

The physical observable is CTF power-spectrum modulation versus spatial frequency and detector position. With the given sampling, wavelength and spherical aberration, the phase is `χ(q)=π λ D q²−(π/2) Cs λ³ q⁴`; a tilted specimen plane has a spatial defocus gradient. For near-normal tilts the specimen prestage geometry can dominate apparent slope, so I use the paired gradient difference rather than the sign of either individual slope. The positive calibration establishes the sign convention: across fits its median horizontal slope is −1.579 Å/pixel. Thus, for an image pair, a positive half-difference `(gx01−gx02)/2` indicates image 01 has negative nominal tilt.

`spectra.py` builds masked Hann-windowed power spectra using both Gaussian-quantile and linear transformations of the equalized ranks. It removes slow spatial intensity variation and masks isolated high-contrast structure, then bins Fourier power into squared-frequency and azimuth sectors. It also repeats the calculation with four overlapping 512×512 windows per 736×736 tile, tracking their real detector coordinates. `fit.py` builds count-weighted CTF correlations, searches the defocus plane, and refines astigmatism and bounded phase nuisance across 11 spectral preprocessing variants. The additional recorded CTF phase is zero; the small global phase nuisance accommodates uncertain amplitude contrast and spectral estimator effects, not arbitrary tile phases. All candidate spectral fits are based on the pixels and physical constants, not labels.

An attempted alternative direct paired registration (`registration.py`) found negligible bandpassed local correlation after phase-correlation translation search (median 0.013, maximum 0.026 across 24 paired tiles). I therefore rejected image correspondence as a reliable signal. No landmarks were assumed to match.

The independently fitted horizontal half-difference medians (A,B,C) are `( +0.267, −0.367, +0.100 )` Å/pixel. The ideal magnitudes `2.1 tan(3°,6°,9°)` are approximately `(0.110,0.221,0.333)`. All 11 variants preserve A01 negative and B01 positive signs; C01 is negative in 9/11 and positive in two high-frequency variants. The half-difference ordering C<A<B holds in most, not all, variants; absolute gradient estimates are noisy enough to compel paired modeling.

## Shared-topography tests

`paired_profile.py` computes the local CTF score versus defocus and profiles out a **shared per-tile** defocus/topography residual between paired views, while fitting their mean intercept difference and differential gradient. It scores all six signed candidate angles and all 48 valid bijections. With astigmatism-adjusted local CTF curves there are 32 correlated configuration variants spanning frequency bands, spatial windows, offset widths and small nuisance penalties. Their best assignments (signed nominal angles of the 01 images in fields A,B,C) are:

- `(-6,+9,-3)` : 21/32
- `(-6,+9,+3)` : 4/32
- `(-9,+6,-3)` : 3/32
- `(+6,+9,-3)` : 3/32
- `(-3,+9,-6)` : 1/32

The high-frequency variants are more ambiguous, and one narrow offset support can truncate candidate curves; I do not interpret raw score margins as calibrated probabilities. The alternate overlapping subpatch spectra substantially stabilize the paired difference. Example broad subpatch profile continuous half-difference estimates align with the preferred signed magnitudes. A common local residual is scientifically motivated by the two images sharing specimen geometry, even when their observed texture cannot be registered with sufficient confidence.

`exact_pair.py` independently performs a physically constrained paired fit. It rotates a pretilted specimen plane by each signed nominal angle. If p,q are the prestage plane slopes, the projected slopes in tilt-axis coordinates are `U=(p cos t−sin t)/(cos t+p sin t)` and `V=q/(cos t+p sin t)`. These are rotated by an axis offset bounded within ±5° and multiplied by the given sampling, 2.1 Å/px. Each view gets a nuisance defocus intercept, astigmatism and bounded global phase. It compares a planar model and a regularized shared local defocus correction (per original tile, not per overlapping window), optimizing over all 48 candidate assignments. Cubic interpolation of CTF correlations and analytic gradients make multiple starts practical. Initial spline indexing error was corrected before successful execution. Across eight spectral variants, two shared-residual settings per variant, the exact best permutation counts are:

- `(-6,+9,-3)` : 8/16
- `(-9,+6,+3)` : 3/16
- `(+6,+9,-3)` : 2/16
- `(-9,+6,-3)` : 2/16
- `(-6,+9,+3)` : 1/16

Broad spectral subpatch fits, shared-residual fits, and the profile-optimization implementation generally favor the preferred result. The two high-frequency families can favor A9/B6 and/or C01 positive. These correlated variants do not justify a probability from frequency counts; they reveal uncertainty in the near-normal labels. The paired profile is more stable than either isolated apparent tilt or a strict global plane in this instance.

## Result and confidence

Chosen association: A01 −6°, A02 +6°, B01 +9°, B02 −9°, C01 −3°, C02 +3°. This is the best-supported exact jointly constrained result, with **moderate rather than high confidence** given that several alternative paired fits differ in A/B ordering and C sign. B01 positive is the most stable sign. The answer contains the exact requested key and integer bijection; the pair constraints and schema were checked. No scoring or ground-truth validation is possible in the blind setting.

Final additional robustness check: `weighted_corr.py` estimates a smooth CTF modulation/noise weight from the OTHER fields and reference, leaving out the pair being evaluated (no label information), then `weighted_exact.py` refits the same constrained physical model. Three of four amplitude-weighted variants selected `(-6,+9,-3)`; the broad full-tile model without shared residual instead selected `(-9,+6,-3)` by a small margin (0.96 score units). Both weighted subpatch fits and the weighted full-tile shared-residual fit favor the chosen answer. This converges with the stronger paired-profile evidence but uncertainty remains. First valid answer: about 3 minutes 7 seconds after start (15:34:40 UTC). Final analysis and audit complete about 5 minutes 45 seconds after start (15:37:18 UTC). All shell actions were isolated using the provided wrapper; no external evidence or ground truth was used. Model identifier unknown. Workspace total ~122 MB including ~29 MB of input images, so derived intermediates are below 120 MB.

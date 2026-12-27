<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A missing image edge can hide a mean change while leaving the first mode distinguishable

For a concentration between zero and stock on an unseen right strip of width 0 < m ≤ 1/2, the missing mean contribution is in [0, m] and the first cosine contribution is in [−2m, 0]. Every value in the mean interval has a bounded completion. A fall in the visible first cosine projection greater than 2m plus the two read-off errors guarantees a fall in the full coefficient. With an interval bound between adjacent readings, the contribution to the projection error is at most the half-range times the absolute integrated cosine weight. Split intervals at the sign change first.

## Assumptions

- Use normalized position x and stock-normalized concentration c on [0, 1]. The mean is ∫ c dx and the first reflecting-wall cosine coefficient is 2∫ c cos(πx) dx.
- Each unobserved profile is continuous on its missing strip with values in [0, 1]. The possible-mean construction imposes no endpoint matching, rate law or conservation across times.
- The projection test uses a common upper bound on the two absolute errors in the visible integrals. Figure coordinates and trapezoidal sums give an estimate only. The strip bound does not include calibration or quadrature error.
- For the marker calculation the profile is continuous. Hold the normalized positions fixed. On every interval it stays between the two readings expanded on each side by ε ≥ 0. This allowance must include both reading error and any excursion between markers. Splitting at x = ½ retains the original concentration range on both halves.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PartialProfile.mean_range](../CellsProofs/Tissue/PartialProfile.lean#L21)
- [CellsProofs.Tissue.PartialProfile.edge_bounds](../CellsProofs/Tissue/PartialProfile.lean#L46)
- [CellsProofs.Tissue.PartialProfile.resolved_drop](../CellsProofs/Tissue/PartialProfile.lean#L76)
- [CellsProofs.Tissue.PartialProfile.constant_part](../CellsProofs/Tissue/PartialProfile.lean#L94)
- [CellsProofs.Tissue.PartialProfile.part_error](../CellsProofs/Tissue/PartialProfile.lean#L106)
- [CellsProofs.Tissue.PartialProfile.between_markers](../CellsProofs/Tissue/PartialProfile.lean#L148)
- [CellsProofs.Tissue.PartialProfile.grid_error](../CellsProofs/Tissue/PartialProfile.lean#L178)
- [CellsProofs.Tissue.PartialProfile.sampled_drop](../CellsProofs/Tissue/PartialProfile.lean#L198)

Proof sources [Imported Mathlib monotonicity of interval integrals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1169) · [Imported Mathlib integral of a constant](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L674) · [Imported Mathlib cosine sign on the right half](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Basic.lean#L455) · [Imported Mathlib lower bound on cosine](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L628) · [Local missing-edge comparison](https://github.com/Eidosoma/Cells/blob/baf2ad33f467d56b95e974971b2822fd0f09a20c/lean/CellsProofs/Tissue/PartialProfile.lean#L76) · [Imported Mathlib fundamental theorem for interval integrals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Imported Mathlib derivative of real sine](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Deriv.lean#L488) · [Imported Mathlib change of variable for a scaled argument](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L741) · [Imported Mathlib sum of adjacent interval integrals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L922) · [Imported Mathlib absolute bound on a finite sum](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234) · [Local projection bound from marker ranges](https://github.com/Eidosoma/Cells/blob/baf2ad33f467d56b95e974971b2822fd0f09a20c/lean/CellsProofs/Tissue/PartialProfile.lean#L198)

## Numerical comparison

**Checked.** Ten profiles of 50 markers give an overlapping mean interval of 0.4955 to 0.5327. With the visible trapezoidal projections fixed, the missing edge leaves a minimum decline of 0.0761. Allowing the profile to vary between markers gives a lower bound of approximately 0.06806 − 2.28828 ε instead. A separate 80-digit calculation of the interval extrema agreed to within 5 × 10⁻¹⁶. These are reference calculations on figure readings.

**Reference calculation**

[Missing-strip bounds](https://github.com/Eidosoma/Cells/blob/baf2ad33f467d56b95e974971b2822fd0f09a20c/lean/CellsProofs/Tissue/PartialProfile.lean) · [Normalized marker coordinates](https://github.com/Eidosoma/Cells/blob/baf2ad33f467d56b95e974971b2822fd0f09a20c/lean/checks/data/periodic_profiles.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/baf2ad33f467d56b95e974971b2822fd0f09a20c/lean/checks/periodic_diffusion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/baf2ad33f467d56b95e974971b2822fd0f09a20c/lean/PROGRESS.md#partial-channel-profiles)

[Evidence checkpoint baf2ad33f467](https://github.com/Eidosoma/Cells/commit/baf2ad33f467d56b95e974971b2822fd0f09a20c)

## Biological evidence

**Open.** A fixed-reference transverse dye profile covering both walls, with projection uncertainty and a separate measure of total tracer.

A uniform allowance of 0.02 of stock between markers would still leave a decline of about 0.0223. At 0.04 the bound leaves the sign open. The reported fit residual supplies no such uniform bound. Mean conservation remains unresolved.

**Unit** fraction of stock concentration

### hamada2023_stopped_channel@1

After flow stops in a 1 mm channel, the experiment uses fixed blank and stock intensity references. The colored concentration markers span about 0 to 0.935 mm. Their partial first cosine projection falls from about 0.365 to 0.158. Fig. 4a, p. 472, blue dye after flow stops. Methods §§2.3–2.5, Eq. 7. [Hamada and de Anna (2023)](https://doi.org/10.1007/s11242-021-01704-0)

- **Evidence role** descriptive

The authors describe wall-to-wall sampling. Only the displayed x range is integrated here. No marker-level uncertainty is reported. The published scatter of fitted diffusivities is a different quantity.

A bounded continuation over the unplotted edge changes the cosine projection by at most 0.130. At the plotted values a drop survives, while the admissible intervals for the mean overlap. This is a transverse profile in a reflecting channel. It supplies no independent whole-volume inventory. [Dataset manifest](../checks/data/periodic_profiles.json) · [Comparison verdict](../PROGRESS.md#partial-channel-profiles)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

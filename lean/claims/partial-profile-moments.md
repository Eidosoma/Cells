<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A missing image edge can hide a mean change while leaving the first mode distinguishable

For a concentration between zero and stock on an unseen right strip of width m ≤ 1/2, the missing mean contribution is in [0, m] and the first cosine contribution is in [−2m, 0]. Every value in the mean interval has a bounded completion. A fall in the visible first cosine projection greater than 2m plus the two read-off errors guarantees a fall in the full coefficient.

## Assumptions

- Use normalized position x and stock-normalized concentration c on [0, 1]. The mean is ∫ c dx and the first reflecting-wall cosine coefficient is 2∫ c cos(πx) dx.
- Each unobserved profile is continuous on its missing strip with values in [0, 1]. The possible-mean construction imposes no endpoint matching, rate law or conservation across times.
- The projection test uses a common upper bound on the two absolute errors in the visible integrals. Figure coordinates and trapezoidal sums give an estimate only. The strip bound does not include calibration or quadrature error.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PartialProfile.mean_range](../CellsProofs/Tissue/PartialProfile.lean#L19)
- [CellsProofs.Tissue.PartialProfile.edge_bounds](../CellsProofs/Tissue/PartialProfile.lean#L44)
- [CellsProofs.Tissue.PartialProfile.resolved_drop](../CellsProofs/Tissue/PartialProfile.lean#L74)

Proof sources [Imported Mathlib monotonicity of interval integrals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1169) · [Imported Mathlib integral of a constant](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L674) · [Imported Mathlib cosine sign on the right half](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Basic.lean#L455) · [Imported Mathlib lower bound on cosine](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L628) · [Local missing-edge comparison](https://github.com/Eidosoma/Cells/blob/123178e4aeee3784d9cf04509987b03060e74a70/lean/CellsProofs/Tissue/PartialProfile.lean#L74)

## Numerical comparison

**Checked.** The reference uses ten profiles of 50 markers each. The mean intervals intersect from 0.4955 to 0.5327. The first and last visible cosine contributions are about 0.3646 and 0.1585. A missing strip of width 0.065 leaves a minimum drop of 0.0761 at the central values. An independent weighted sum reproduced the integrals to within 5 × 10⁻¹⁶. This is a reference calculation on images.

**Reference calculation**

[Missing-strip bounds](https://github.com/Eidosoma/Cells/blob/123178e4aeee3784d9cf04509987b03060e74a70/lean/CellsProofs/Tissue/PartialProfile.lean) · [Normalized marker coordinates](https://github.com/Eidosoma/Cells/blob/123178e4aeee3784d9cf04509987b03060e74a70/lean/checks/data/periodic_profiles.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/123178e4aeee3784d9cf04509987b03060e74a70/lean/checks/periodic_diffusion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/123178e4aeee3784d9cf04509987b03060e74a70/lean/PROGRESS.md#partial-channel-profiles)

[Evidence checkpoint 123178e4aeee](https://github.com/Eidosoma/Cells/commit/123178e4aeee3784d9cf04509987b03060e74a70)

## Biological evidence

**Open.** A fixed-reference transverse dye profile covering both walls, with projection uncertainty and a separate measure of total tracer.

A drop survives equal absolute errors below 0.038 per visible projection. The study reports no such error bound. Mean conservation remains unresolved.

**Unit** fraction of stock concentration

### hamada2023_stopped_channel@1

After flow stops in a 1 mm channel, the experiment uses fixed blank and stock intensity references. The colored concentration markers span about 0 to 0.935 mm. Their partial first cosine projection falls from about 0.365 to 0.158. Fig. 4a, p. 472, blue dye after flow stops. Methods §§2.3–2.5, Eq. 7. [Hamada and de Anna (2023)](https://doi.org/10.1007/s11242-021-01704-0)

- **Evidence role** descriptive

The authors describe wall-to-wall sampling. Only the displayed x range is integrated here. No marker-level uncertainty is reported. The published scatter of fitted diffusivities is a different quantity.

A bounded continuation over the unplotted edge changes the cosine projection by at most 0.130. At the plotted values a drop survives, while the admissible intervals for the mean overlap. This is a transverse profile in a reflecting channel. It supplies no independent whole-volume inventory. [Dataset manifest](../checks/data/periodic_profiles.json) · [Comparison verdict](../PROGRESS.md#partial-channel-profiles)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

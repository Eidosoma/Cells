<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Bounds on empty binder certify each free ligand concentration

For one binding site shared by any finite set of competitors, the empty binder solves a decreasing scalar balance. Two endpoint inequalities enclose every free concentration and can certify or exclude a relative error target.

## Assumptions

- The binder is empty or holds a single copy of exactly one ligand. Its total B and every ligand total Tᵢ are positive. All concentrations are in mM. The association coefficient Kᵢ in mM⁻¹ is the exponential of the occupied form’s log weight relative to the empty form at 1 mM.
- The log-weight equilibrium uses ideal concentrations. The [scalar balance](../docs/EXAMPLES.md#binding-free-pool) keeps B − Σ Tᵢ as a signed real quantity. Bounds on the Kᵢ and the two endpoint signs must enclose the true values. The proof does not assume that a Newton solve converges.
- The error test compares a positive true concentration with an interval containing the reported result. Its tolerance lies between zero and one. In one mixture the ratio of two bound-to-free ratios is Kᵢ/Kⱼ. Comparing ligand preference across assays also assumes that the ranking survives the change in assay conditions.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingFreePool.solution](../CellsProofs/Chemistry/BindingFreePool.lean#L38)
- [CellsProofs.Chemistry.BindingFreePool.reduction](../CellsProofs/Chemistry/BindingFreePool.lean#L46)
- [CellsProofs.Chemistry.BindingFreePool.selectivity](../CellsProofs/Chemistry/BindingFreePool.lean#L85)
- [CellsProofs.Chemistry.BindingFreePool.quadratic](../CellsProofs/Chemistry/BindingFreePool.lean#L99)
- [CellsProofs.Chemistry.BindingFreePool.direct](../CellsProofs/Chemistry/BindingFreePool.lean#L130)
- [CellsProofs.Chemistry.BindingFreePool.balanced](../CellsProofs/Chemistry/BindingFreePool.lean#L144)
- [CellsProofs.Chemistry.BindingFreePool.free_order](../CellsProofs/Chemistry/BindingFreePool.lean#L159)
- [CellsProofs.Chemistry.BindingFreePool.available_order](../CellsProofs/Chemistry/BindingFreePool.lean#L166)
- [CellsProofs.Chemistry.BindingFreePool.bracket](../CellsProofs/Chemistry/BindingFreePool.lean#L173)
- [CellsProofs.Chemistry.BindingFreePool.secant](../CellsProofs/Chemistry/BindingFreePool.lean#L192)
- [CellsProofs.Chemistry.BindingFreePool.tighten](../CellsProofs/Chemistry/BindingFreePool.lean#L228)
- [CellsProofs.Chemistry.BindingFreePool.enclose](../CellsProofs/Chemistry/BindingFreePool.lean#L271)
- [CellsProofs.Chemistry.BindingFreePool.component](../CellsProofs/Chemistry/BindingFreePool.lean#L287)
- [CellsProofs.Chemistry.BindingFreePool.at_equilibrium](../CellsProofs/Chemistry/BindingFreePool.lean#L296)
- [CellsProofs.Chemistry.BindingFreePool.certify](../CellsProofs/Chemistry/BindingFreePool.lean#L309)
- [CellsProofs.Chemistry.BindingFreePool.exclude](../CellsProofs/Chemistry/BindingFreePool.lean#L317)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib div_le_div_of_nonneg_left and div_le_div₀, imported to propagate positive quotient bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1202-L1213) · [Mathlib Finset.sum_le_sum, imported via the additive version for the balance and secant bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L104-L108) · [Mathlib Real.sqrt_le_iff and Real.le_sqrt, imported for the local quadratic bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Sqrt.lean#L200-L214)

Uses [Which ligand totals admit a positive binding equilibrium?](binding-equilibrium-feasibility.md)

## Numerical comparison

**Failed.** In the [D600 CPU replay](../PROGRESS.md#binding-free-pool), all 18 accepted results met a relative tolerance of 10⁻¹³ on the input totals. Ten met that tolerance for the free species. All eight strong-binding results missed, including both neighbors of a 0.5 mM input. At equal totals and log weights 80 the true free concentration is about 2.12418 × 10⁻¹⁸ mM per ligand. NumPy returned 0.6463 times that value and compiled CPU JAX returned 19.6186 times it. Accuracy of each free species is an additional diagnostic.

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Exact direction signs and inventory floors](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L214-L402) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Step selection and free logs](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L841-L1158) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1234-L1238) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1511-L1608) · [Free-pool bounds and selectivity](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Kernel read and integer square-root bounds](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_inverse.py) · [Exponential interval at a rational argument](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_trial.py#L55-L68) · [Scalar exponential bounds](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_pivot.py#L24-L36) · [NMR mixtures and separate affinity estimates](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/data/competitive_binding.json) · [Competition results](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/PROGRESS.md#competitive-ligand-preference) · [Replay commands](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/docs/CPU_REPLAYS.md#binding-free-pool) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_free_pool.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/PROGRESS.md#binding-free-pool)

[Tested engine 747b7e3832dc](https://github.com/Eidosoma/Cells/commit/747b7e3832dc03a47a08859cd6e25f32776fa56d) · [Evidence checkpoint f7e256ce7c25](https://github.com/Eidosoma/Cells/commit/f7e256ce7c2597fcd341c2755b40ad3f59569263)

## Biological evidence

**Open.** At equilibrium, compare the bound-to-free concentration ratio of one competitor with that of the other, using separate affinity estimates for the prediction. Testing the absolute free pools would require calibrated concentrations of the free species in the same mixture.

- [In a mixture with two competing guests, the guest with greater separately estimated affinity has the larger bound-to-free ratio.](../WET_LAB_EVIDENCE.md#pair-competitive-ligand-preference) · Supported by both studies

Both titrations give the predicted ordering. The shared empty binder cancels in the ratio. Neither ratio tests the free concentrations near stoichiometric saturation.

**Unit** relative affinity (dimensionless)

### alnajjar2021_cb7@1

The mixture contains 1.0 mM CB7, 1.6 mM PXD and 5.7 mM HMD in D₂O at pD 7.4. Figure 4 reports the PXD to HMD relative affinity from resolved free and bound proton NMR signals. Table 1 gives the separate fluorescence estimates. [Alnajjar, Nau and Hennig (2021)](https://doi.org/10.1039/D1OB01304A)

- **Evidence role** descriptive
- **Fit** Separate fluorescence displacement in water with a shared berberine reference, 2.00 × 10¹⁰ and 1.22 × 10⁹ M⁻¹
- **Evaluation** Figure 4 NMR selectivity in one mixture
- **Excluded** Reconstruction from rounded peak integrals
- **Observed** 17.7 relative affinity (dimensionless)
- **Predicted** 16.39 relative affinity (dimensionless)

The reported SD of 1.4 covers six combinations of peaks from one spectrum. The authors correct a host overlap. Both fluorescence fits use six titrations and share reference uncertainty.

The fluorescence-based prediction and NMR ratio favor PXD. The different solvents and shared fluorescence standard limit interpretation of the magnitude. [Dataset manifest](../checks/data/competitive_binding.json) · [Comparison verdict](../PROGRESS.md#competitive-ligand-preference)

### tobajas2023_host4@1

Pyridine N-oxides 7 and 9 compete for host 4 in CDCl₃ at 298 K. [Supporting Figure S108 b–e](https://www.rsc.org/suppdata/d3/sc/d3sc01027a/d3sc01027a1.pdf#page=77) gives one competition series. Table S2 gives the separate calorimetry estimates for host 4. [Tobajas-Curiel et al. (2023)](https://doi.org/10.1039/D3SC01027A)

- **Evidence role** descriptive
- **Fit** Separate calorimetry in chloroform, 3.2 × 10⁶ and 5.4 × 10⁵ M⁻¹
- **Evaluation** Reported 7 to 9 NMR selectivity over four mixtures
- **Excluded** Figure S108a lacks guest 9
- **Observed** 6.3 relative affinity (dimensionless)
- **Predicted** 5.93 relative affinity (dimensionless)

Figure S108 reports ±0.7 without defining the statistic in the caption. The four mixtures belong to one titration. The calorimetry table gives twice the SD from at least two repeats, with one spread rounded to zero.

Both methods favor guest 7. The competition series gives one ratio and cannot establish the sensitivity to small changes in either ligand total. [Dataset manifest](../checks/data/competitive_binding.json) · [Comparison verdict](../PROGRESS.md#competitive-ligand-preference)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

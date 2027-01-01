<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Bounds on empty binder certify each free ligand concentration

For one binding site shared by any finite set of competitors, the empty binder solves a decreasing scalar balance. Two endpoint inequalities enclose every free concentration and can certify or exclude a relative error target.

A [normalized residual](../docs/EXAMPLES.md#binding-residual) s at positive trial t satisfies (b − t)/b ≤ s ≤ (b − t)/t for the true empty concentration b. The Newton update n = t(1+s) satisfies 0 ≤ (b − n)/b ≤ ((b − t)/b)².

## Assumptions

- The binder is empty or holds a single copy of exactly one ligand. Its total B and every ligand total Tᵢ are positive. All concentrations are in mM. The association coefficient Kᵢ in mM⁻¹ is the exponential of the occupied form’s log weight relative to the empty form at 1 mM.
- The log-weight equilibrium uses ideal concentrations. The [scalar balance](../docs/EXAMPLES.md#binding-free-pool) keeps B − Σ Tᵢ as a signed real quantity. Bounds on the Kᵢ and the two endpoint signs must enclose the true values. The proof does not assume that a Newton solve converges.
- The error test compares a positive true concentration with an interval containing the reported result. Its tolerance lies between zero and one. In one mixture the ratio of two bound-to-free ratios is Kᵢ/Kⱼ. Comparing ligand preference across assays also assumes that the ranking survives the change in assay conditions.
- For t in mM let xᵢ(t) = Tᵢ/(1 + Kᵢ t), F(t) = B − Σ Tᵢ + Σ xᵢ(t) and s = (F(t) − t) / (t (1 + Σ Kᵢ xᵢ(t)/(1 + Kᵢ t))). The Newton bound uses exact real arithmetic. A nonpositive proposal is outside the domain of the next trial.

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
- [CellsProofs.Chemistry.BindingResidual.derivative](../CellsProofs/Chemistry/BindingResidual.lean#L27)
- [CellsProofs.Chemistry.BindingResidual.slopes](../CellsProofs/Chemistry/BindingResidual.lean#L55)
- [CellsProofs.Chemistry.BindingResidual.signed](../CellsProofs/Chemistry/BindingResidual.lean#L84)
- [CellsProofs.Chemistry.BindingResidual.round_out](../CellsProofs/Chemistry/BindingResidual.lean#L104)
- [CellsProofs.Chemistry.BindingResidual.window](../CellsProofs/Chemistry/BindingResidual.lean#L147)
- [CellsProofs.Chemistry.BindingResidual.width](../CellsProofs/Chemistry/BindingResidual.lean#L173)
- [CellsProofs.Chemistry.BindingResidual.at_equilibrium](../CellsProofs/Chemistry/BindingResidual.lean#L180)
- [CellsProofs.Chemistry.BindingResidual.step_error](../CellsProofs/Chemistry/BindingResidual.lean#L198)
- [CellsProofs.Chemistry.BindingResidual.safe_lower](../CellsProofs/Chemistry/BindingResidual.lean#L213)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib div_le_div_of_nonneg_left and div_le_div₀, imported to propagate positive quotient bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1202-L1213) · [Mathlib Finset.sum_le_sum, imported via the additive version for the balance and secant bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L104-L108) · [Mathlib Real.sqrt_le_iff and Real.le_sqrt, imported for the local quadratic bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Sqrt.lean#L200-L214) · [Mathlib HasDerivAt.div, imported for the single-site residual derivative](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Inv.lean#L143-L146) · [Mathlib MonovaryOn.sub_mul_sub_nonneg and AntivaryOn.sub_mul_sub_nonpos, imported for the local signed error bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Monovary.lean#L455-L456)

Uses [Which ligand totals admit a positive binding equilibrium?](binding-equilibrium-feasibility.md)

## Numerical comparison

**Checked.** [On D606](../PROGRESS.md#d606-binding), all 18 synthetic cases passed for the free concentrations. The residual check confirmed 116/116 readings across 28 synthetic and mixture cases, including both neighbors of the 0.5 mM input at log weight 80.

[D602](../PROGRESS.md#d602-binding) reproduced the eight strong-binding misses. A [single residual](../PROGRESS.md#d602-binding-controls) confirmed the earlier intervals on 116 readings, 84 within tolerance and 32 outside. The separate scalar correction met the tolerance on all 116. The published solver is still scored on its original output.

In the [D600 CPU replay](../PROGRESS.md#binding-free-pool), all 18 accepted results met a relative tolerance of 10⁻¹³ on the input totals. Ten met that tolerance for the free species. All eight strong-binding results missed, including both neighbors of a 0.5 mM input. At equal totals and log weights 80 the true free concentration is about 2.12418 × 10⁻¹⁸ mM per ligand. NumPy returned 0.6463 times that value and compiled CPU JAX returned 19.6186 times it. Accuracy of each free species is an additional diagnostic.

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L132-L214) · [Exact direction signs and inventory floors](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L217-L405) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L408-L645) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L648-L712) · [Step selection and free logs](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L1685-L1788) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L1864-L1868) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L2180-L2277) · [Newton iteration](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L979-L1235) · [Strong-binding refinement and convergence](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L1256-L1682) · [Free-pool bounds and selectivity](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Kernel read and integer square-root bounds](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_inverse.py) · [Exponential interval at a rational argument](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_trial.py#L55-L68) · [Scalar exponential bounds](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_pivot.py#L24-L36) · [NMR mixtures and separate affinity estimates](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/data/competitive_binding.json) · [Competition results](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#competitive-ligand-preference) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_free_pool.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-binding)

[Tested engine 1e8646121953](https://github.com/Eidosoma/Cells/commit/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Reference calculation**

[Signed residual and component bounds](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingResidual.lean) · [Free concentration and mixture reader](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_free_pool.py) · [Mixture inputs](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/data/competitive_binding.json) · [Rational exponential enclosures](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_pivot.py#L24-L36) · [Single-site reduction](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_residual.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-binding)

[Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Engine** `cells.binding.rapid_binding@1`

[Signed excess before scalar iteration](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L217-L256) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L1864-L1868) · [Ill conditioning and change of conservation rows](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L753-L846) · [Lag and conservation solve](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L2040-L2177) · [Form weights and normalization](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L408-L563) · [Free concentration and mixture reader](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_free_pool.py) · [Mixture inputs](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/data/competitive_binding.json) · [Rational exponential enclosures](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_pivot.py#L24-L36) · [Single-site reduction](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-binding) · [Newton update and residual enclosure](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingResidual.lean) · [Decision bounds at trial logs](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingEqualDrive.lean) · [Residual classifier](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_residual.py) · [Direct lag read](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_inverse.py) · [Original voxel read and equal-drive grid](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_voxel_lag.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_refinement.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-binding)

[Tested engine 1e8646121953](https://github.com/Eidosoma/Cells/commit/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Exact direction signs and inventory floors](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L214-L402) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Step selection and free logs](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L912-L1229) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1305-L1309) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1621-L1718) · [Free-pool bounds and selectivity](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Kernel read and integer square-root bounds](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_inverse.py) · [Exponential interval at a rational argument](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_trial.py#L55-L68) · [Scalar exponential bounds](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_pivot.py#L24-L36) · [NMR mixtures and separate affinity estimates](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/data/competitive_binding.json) · [Competition results](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#competitive-ligand-preference) · [Replay commands](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#d602-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_free_pool.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#d602-binding)

[Tested engine 8071067f5faf](https://github.com/Eidosoma/Cells/commit/8071067f5faf2246cec7756137bc9e4458604e80) · [Evidence checkpoint 09c4edfd6224](https://github.com/Eidosoma/Cells/commit/09c4edfd622424857ee93fb942042e921cabc311)

**Reference calculation**

[Signed residual and component bounds](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingResidual.lean) · [Free concentration and mixture reader](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_free_pool.py) · [Mixture inputs](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/data/competitive_binding.json) · [Rational exponential enclosures](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_pivot.py#L24-L36) · [Single-site reduction](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#d602-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_residual.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#d602-binding-controls)

[Evidence checkpoint 09c4edfd6224](https://github.com/Eidosoma/Cells/commit/09c4edfd622424857ee93fb942042e921cabc311)

**Engine** `cells.binding.rapid_binding@1`

[Signed excess before scalar iteration](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L214-L253) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1305-L1309) · [Ill conditioning and change of conservation rows](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L727-L795) · [Lag and conservation solve](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1481-L1618) · [Form weights and normalization](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L405-L538) · [Free concentration and mixture reader](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_free_pool.py) · [Mixture inputs](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/data/competitive_binding.json) · [Rational exponential enclosures](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_pivot.py#L24-L36) · [Single-site reduction](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingFreePool.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#d602-binding) · [Newton update and residual enclosure](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingResidual.lean) · [Decision bounds at trial logs](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingEqualDrive.lean) · [Residual classifier](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_residual.py) · [Direct lag read](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_inverse.py) · [Original voxel read and equal-drive grid](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_voxel_lag.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_refinement.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#d602-binding-controls)

[Tested engine 8071067f5faf](https://github.com/Eidosoma/Cells/commit/8071067f5faf2246cec7756137bc9e4458604e80) · [Evidence checkpoint 09c4edfd6224](https://github.com/Eidosoma/Cells/commit/09c4edfd622424857ee93fb942042e921cabc311)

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

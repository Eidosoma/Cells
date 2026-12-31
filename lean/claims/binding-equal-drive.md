<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Accurate ligand totals can give the wrong lag decision

For two equally driven ligands competing for a single site, either free log lag is t f²/J with f = pb/(xB + pb). At log weight 80 the exact voxel lag falls below 0.001 pX at 2⁻¹²⁴ fmol/s per ligand and above it at twice that drive. Nearby states meeting a 10⁻¹³ relative tolerance on both ligand totals can reverse either decision.

## Assumptions

- Use free ligand concentrations x, empty binder b, either bound concentration p and total binder B = b + 2p in mM. Each association step has the same positive one-way flux J in mM/s. A drive t in mM/s enters each free ligand. Hold the binder total constant.
- Differentiate the equilibrium relations with fixed association coefficients. The [linear lag calculation](../docs/EXAMPLES.md#binding-equal-drive) imposes ligand and binder conservation and subtracts the equilibrium drift from each drive.
- For the two decisions use 1 pL, 1 fmol of binder, 0.5 fmol of each ligand and an on-rate of 1 mM⁻¹ s⁻¹. The pX lag is the absolute natural-log lag divided by ln 10. The concentration bands describe exact mass action at trial logs. They make no assumption about a floating-point solver.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingEqualDrive.binding_step](../CellsProofs/Chemistry/BindingEqualDrive.lean#L22)
- [CellsProofs.Chemistry.BindingEqualDrive.drift](../CellsProofs/Chemistry/BindingEqualDrive.lean#L47)
- [CellsProofs.Chemistry.BindingEqualDrive.lag](../CellsProofs/Chemistry/BindingEqualDrive.lean#L59)
- [CellsProofs.Chemistry.BindingEqualDrive.at_balance](../CellsProofs/Chemistry/BindingEqualDrive.lean#L97)
- [CellsProofs.Chemistry.BindingEqualDrive.decisions](../CellsProofs/Chemistry/BindingEqualDrive.lean#L132)
- [CellsProofs.Chemistry.BindingEqualDrive.total_tolerance](../CellsProofs/Chemistry/BindingEqualDrive.lean#L180)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib HasDerivAt.mul, specialized to the product of free ligand and empty binder](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L200-L203) · [Mathlib HasDerivAt.const_mul, specialized to a fixed association coefficient](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L282-L285) · [Mathlib HasDerivAt.unique, imported to identify the bound-form drift](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Basic.lean#L372-L373) · [Mathlib Real.exp_one_gt_d9 and Real.exp_one_lt_d9, imported for the local coefficient and log bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L32-L36)

Uses [Conservation rows can lose the free amounts in a binding lag calculation](binding-lag-conservation.md) · [Bounds on empty binder certify each free ligand concentration](binding-free-pool.md)

## Numerical comparison

**Failed.** The [D600 voxel replay](../PROGRESS.md#binding-equal-drive) met the relative lag tolerance 2⁻⁴⁵ and the decision rule on 14/28 checks. All ordinary readings passed. Under strong binding NumPy raised a singular-matrix error and compiled CPU JAX returned an infinite maximum. Supplying reference free logs directly to the lag routine gave 6/12. The two decision reversals in the proof refer to finite trial states.

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Exact direction signs and inventory floors](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L214-L402) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Direct solve and conditioning test](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L689-L724) · [Basis for a weak direction](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L727-L838) · [Step selection and free logs](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L841-L1158) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1234-L1238) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1511-L1608) · [Lag and conservation solve](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1410-L1508) · [Closure parameters](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/numerics/continuum_grid.py#L3002-L3029) · [Buffered voxel equilibrium](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/numerics/continuum_grid.py#L3077-L3143) · [Maximum lag and decision](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/numerics/continuum_grid.py#L3724-L3805) · [Equal-drive drift, lag and real-arithmetic decision bounds](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingEqualDrive.lean) · [Symmetric equilibrium and root bounds](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingInverse.lean) · [Equilibrium read and direct lag control](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_inverse.py) · [Rational exponential bounds](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_resolution.py#L17-L30) · [Equal-drive command and readout](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/docs/CPU_REPLAYS.md#binding-equal-drive) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_voxel_lag.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/PROGRESS.md#binding-equal-drive)

[Tested engine 747b7e3832dc](https://github.com/Eidosoma/Cells/commit/747b7e3832dc03a47a08859cd6e25f32776fa56d) · [Evidence checkpoint f7e256ce7c25](https://github.com/Eidosoma/Cells/commit/f7e256ce7c2597fcd341c2755b40ad3f59569263)

## Biological evidence

**Open.** For a known concentration of one competitive binder, increase both ligand totals at the same calibrated rate and measure free ligand lag relative to a separate equilibrium series. The calculation also needs one-way flux estimates. Equilibrium competition alone cannot establish this transient response.

**Unit** pX

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

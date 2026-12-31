<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Conservation rows can lose the free amounts in a binding lag calculation

At a symmetric three-form read the exact conservation matrix has positive determinant. At log weight 80 its nearest binary64 entries give a singular matrix. Combining the species counts before forming the matrix gives a positive last pivot with no subtraction in its formula.

## Assumptions

- The same exclusive binder has concentrations x for each free ligand, b for the empty binder and p for each bound form. All three are positive. The [conservation rows](../docs/EXAMPLES.md#binding-lag) count both ligand totals and the binder total.
- The singular example uses the exact equilibrium at 0.5 mM of each ligand and 1 mM binder. A separate real-arithmetic bound shows why a relative total residual below 10⁻¹³ can coexist with a twentyfold free-concentration error.
- For opposite drives t and −t, take opposite free lags, opposite bound lags and zero base lag. Each binding step carries the same positive one-way flux J. Conservation and the linearized flux balance give the free lag t[p/(x+p)]²/J. This specialization makes no general claim about floating-point solvers.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingInverse.conservation](../CellsProofs/Chemistry/BindingInverse.lean#L222)
- [CellsProofs.Chemistry.BindingInverse.gram_loss](../CellsProofs/Chemistry/BindingInverse.lean#L248)
- [CellsProofs.Chemistry.BindingInverse.lag_response](../CellsProofs/Chemistry/BindingInverse.lean#L283)
- [CellsProofs.Chemistry.BindingInverse.free_pivot](../CellsProofs/Chemistry/BindingInverse.lean#L304)
- [CellsProofs.Chemistry.BindingInverse.residual_scale](../CellsProofs/Chemistry/BindingInverse.lean#L326)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib Matrix.det_fin_three, imported for the exact determinant](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/Determinant/Basic.lean#L818-L826) · [Mathlib Matrix.vecMul_diagonal, imported to weight each species by its concentration](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Matrix/Mul.lean#L657-L660)

Uses [Rounding the inverse can erase the response to opposite ligand changes](binding-inverse-resolution.md)

## Numerical comparison

**Failed.** [D597](../PROGRESS.md#d597-binding-lag) passed 6/12 native lag checks. With log weight 80 NumPy raised a singular-matrix error and compiled CPU JAX returned NaNs, including at zero drive. Prescribing the reference logs left the failures unchanged. [Rewriting the conservation rows](../docs/CPU_REPLAYS.md#d597-binding) before multiplication passed all 12 controls. Only the native result sets the verdict.

**Engine** `cells.binding.rapid_binding@1`

[Statistical weights and covariance](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L351-L466) · [Hessian and raw solve](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L536-L578) · [Free and bound species](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L958-L962) · [Network and masks](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L1164-L1261) · [Native Newton read and validity](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L824-L882) · [First-order lag and both solves](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L1096-L1161) · [Exponential bounds at the binary log](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/checks/binding_pivot.py#L24-L36) · [Rational bounds and nearest binary64 entry](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/checks/binding_resolution.py#L17-L30) · [Signed-word grid and nearest entry](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Exact reference for both checks](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/CellsProofs/Chemistry/BindingInverse.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/docs/CPU_REPLAYS.md#d597-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/checks/binding_inverse.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/PROGRESS.md#d597-binding-lag)

[Tested engine 0e0912284c8d](https://github.com/Eidosoma/Cells/commit/0e0912284c8d66ecde5ae1b2961ffb2688779d7d) · [Evidence checkpoint afdc9d26f0ec](https://github.com/Eidosoma/Cells/commit/afdc9d26f0ec189e6a960b377281fb99c4925fc2)

## Biological evidence

**Open.** Measure free and bound ligand changes during opposite total drives, with independently measured equilibrium concentrations and one-way fluxes. The numerical loss of a constraint is a computational question.

**Unit** lag in log concentration

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Rounding the inverse can erase the response to opposite ligand changes

Two ligands compete for a single binder. At equal totals the derivative of the free logs along (1, −1) is (2, −2) per fmol. At log weight 80 the four exact entries of the inverse round to one number, so the stored matrix gives zero in that direction.

## Assumptions

- The node volume is 1 pL. Binder total is 1 mM and each ligand total is 0.5 mM. Concentrations x and y are expressed in mM. The empty and two mutually exclusive bound forms have weights 1, Kx and Ky with K > 0.
- The derivative holds the binder total fixed. At symmetry the free concentration is x = 1/(1 + √(1 + 4K)). The [two directional responses](../docs/EXAMPLES.md#binding-inverse) determine the inverse in real arithmetic.
- For K = exp(80), round each exact inverse entry separately to a nearest binary64 number. The word model includes all finite binary64 values and allows larger exponent ranges. The nearest number lies within the normal range. The spacing bound also applies to non-nearest words of magnitude above 2⁵⁶.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingInverse.balance](../CellsProofs/Chemistry/BindingInverse.lean#L21)
- [CellsProofs.Chemistry.BindingInverse.unique](../CellsProofs/Chemistry/BindingInverse.lean#L41)
- [CellsProofs.Chemistry.BindingInverse.inverse](../CellsProofs/Chemistry/BindingInverse.lean#L68)
- [CellsProofs.Chemistry.BindingInverse.opposite](../CellsProofs/Chemistry/BindingInverse.lean#L78)
- [CellsProofs.Chemistry.BindingInverse.free_bounds](../CellsProofs/Chemistry/BindingInverse.lean#L96)
- [CellsProofs.Chemistry.BindingInverse.center_bounds](../CellsProofs/Chemistry/BindingInverse.lean#L117)
- [CellsProofs.Chemistry.BindingInverse.stored_opposite](../CellsProofs/Chemistry/BindingInverse.lean#L181)
- [CellsProofs.Chemistry.BindingInverse.contrast_floor](../CellsProofs/Chemistry/BindingInverse.lean#L197)
- [CellsProofs.Chemistry.BindingResolution.unique_entry](../CellsProofs/Chemistry/BindingResolution.lean#L119)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib Matrix.inv_eq_right_inv, imported to identify the locally derived inverse](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/NonsingularInverse.lean#L457-L459) · [Mathlib Real.exp_one_near_20, imported for the root and rounding bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L25-L30)

Uses [Total ligand increases with its own free concentration](binding-ligand-response.md)

## Numerical comparison

**Checked.** [D602](../PROGRESS.md#d602-binding) matched all four inverse entry targets. The opposite response is still lost after rounding the strong-binding matrix.

The [D600 replay](../PROGRESS.md#binding-recheck) matched the entry tolerance in 4/4 cases. At log weight 80 the four entries round to the same number. The stored action is now (0, 0), while the exact response remains (2, −2) per fmol. The raw solve on the singular rounded matrix gave (4, 0) as a separate diagnostic. The numerical verdict concerns the entries.

[D597](../PROGRESS.md#d597-binding-inverse) passed 2/4 entry checks at a prescribed log. Both CPU backends passed at log weight 0. At 80 entries near 1.80 × 10¹⁶ should have been about 1.18 × 10¹⁷ per fmol. The stored action and the raw solve each gave (4, 0). Even a correctly rounded matrix loses the response. The [reader](../docs/CPU_REPLAYS.md#d597-binding) records both diagnostics separately.

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Direct solve and conditioning test](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L689-L724) · [Basis for a weak direction](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L798-L909) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1305-L1309) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1621-L1718) · [Stored free-log sensitivity](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1397-L1478) · [Exponential bounds at the binary log](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_pivot.py#L24-L36) · [Rational bounds and nearest binary64 entry](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_resolution.py#L17-L30) · [Signed-word grid and nearest entry](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Exact reference for both checks](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingInverse.lean) · [Weight and drive controls](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#d597-binding) · [Replay commands](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#d602-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_inverse.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#d602-binding)

[Tested engine 8071067f5faf](https://github.com/Eidosoma/Cells/commit/8071067f5faf2246cec7756137bc9e4458604e80) · [Evidence checkpoint 09c4edfd6224](https://github.com/Eidosoma/Cells/commit/09c4edfd622424857ee93fb942042e921cabc311)

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Direct solve and conditioning test](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L689-L724) · [Basis for a weak direction](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L727-L838) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1234-L1238) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1511-L1608) · [Stored free-log sensitivity](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1326-L1407) · [Exponential bounds at the binary log](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_pivot.py#L24-L36) · [Rational bounds and nearest binary64 entry](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_resolution.py#L17-L30) · [Signed-word grid and nearest entry](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Exact reference for both checks](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingInverse.lean) · [Weight and drive controls](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/docs/CPU_REPLAYS.md#d597-binding) · [Replay commands](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/docs/CPU_REPLAYS.md#binding-free-pool) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_inverse.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/PROGRESS.md#binding-recheck)

[Tested engine 747b7e3832dc](https://github.com/Eidosoma/Cells/commit/747b7e3832dc03a47a08859cd6e25f32776fa56d) · [Evidence checkpoint f7e256ce7c25](https://github.com/Eidosoma/Cells/commit/f7e256ce7c2597fcd341c2755b40ad3f59569263)

**Engine** `cells.binding.rapid_binding@1`

[Statistical weights and covariance](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L351-L466) · [Hessian and raw solve](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L536-L578) · [Free and bound species](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L958-L962) · [Network and masks](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L1164-L1261) · [Stored sensitivity block](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/rapid_binding.py#L1050-L1094) · [Exponential bounds at the binary log](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/checks/binding_pivot.py#L24-L36) · [Rational bounds and nearest binary64 entry](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/checks/binding_resolution.py#L17-L30) · [Signed-word grid and nearest entry](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Exact reference for both checks](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/CellsProofs/Chemistry/BindingInverse.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/docs/CPU_REPLAYS.md#d597-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/checks/binding_inverse.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/afdc9d26f0ec189e6a960b377281fb99c4925fc2/lean/PROGRESS.md#d597-binding-inverse)

[Tested engine 0e0912284c8d](https://github.com/Eidosoma/Cells/commit/0e0912284c8d66ecde5ae1b2961ffb2688779d7d) · [Evidence checkpoint afdc9d26f0ec](https://github.com/Eidosoma/Cells/commit/afdc9d26f0ec189e6a960b377281fb99c4925fc2)

## Biological evidence

**Open.** Measure both free log concentrations during small opposite changes in the totals at fixed binder amount and volume. The rounding limit itself concerns storage.

**Unit** change in free log concentration per fmol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

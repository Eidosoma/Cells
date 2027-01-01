<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# An inverse sum bounds the response to a common ligand change

For two competing release forms let Q be the sum of the exact response entries and S the sum of the inverse entries. The estimate 4/S underestimates Q by (a − b)²/(4c + Q) for row sums a and b and cross entry −c. In a weak common direction the relative bias can be smaller than a binary64 rounding unit.

## Assumptions

- Use a 1 mM binder with weights 1, 1/x and 1/y and free concentrations x and y expressed in mM. The two ligands each have release count one. The 1 pL volume makes the numerical inverse entries per fmol equal to those per mM.
- Q is the change in the sum of the ligand totals when both free logs increase at unit rate. S uses the inverse in real arithmetic. The [bias formula](../docs/EXAMPLES.md#binding-common-mode) uses positive row sums a and b and cross entry −c, where c > 0.
- For the relative bias bound 2⁻⁵⁵ both free logs must be at most −40 and c greater than 1/8. An observed inverse sum within relative error ε < 1 gives a relative error bound (ε + 2⁻⁵⁵)/(1 − ε) for the reciprocal estimate.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingCommonMode.releases](../CellsProofs/Chemistry/BindingCommonMode.lean#L22)
- [CellsProofs.Chemistry.BindingCommonMode.sum_block](../CellsProofs/Chemistry/BindingCommonMode.lean#L33)
- [CellsProofs.Chemistry.BindingCommonMode.sum_inverse](../CellsProofs/Chemistry/BindingCommonMode.lean#L38)
- [CellsProofs.Chemistry.BindingCommonMode.gap](../CellsProofs/Chemistry/BindingCommonMode.lean#L53)
- [CellsProofs.Chemistry.BindingCommonMode.below](../CellsProofs/Chemistry/BindingCommonMode.lean#L60)
- [CellsProofs.Chemistry.BindingCommonMode.weak](../CellsProofs/Chemistry/BindingCommonMode.lean#L78)
- [CellsProofs.Chemistry.BindingCommonMode.transfer](../CellsProofs/Chemistry/BindingCommonMode.lean#L92)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib Matrix.inv_eq_right_inv, imported to identify the locally derived inverse](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/NonsingularInverse.lean#L457-L459) · [Mathlib Real.exp_neg_one_lt_d9, imported through BindingResolution for the weak-response bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L44-L46) · [Mathlib Real.exp_one_near_20, used by the rational reader to enclose the inverse sum](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L25-L30)

Uses [Total ligand increases with its own free concentration](binding-ligand-response.md)

## Numerical comparison

**Checked.** [On D606](../PROGRESS.md#d606-binding), all ten inverse sums passed. The reciprocal comparison at the two weak inputs passed on both backends.

[D602](../PROGRESS.md#d602-binding) reproduced all ten inverse sums and the four weak-response controls.

The [D600 inverse sum](../PROGRESS.md#binding-common-mode) met the 2⁻⁴⁵ relative limit on 10/10 CPU readings. At the four weak readings the stored response summed to zero, while the reciprocal recovered Q to within 4.5 × 10⁻¹⁶ relative error. The estimate at logs (−2, −3) was 2.34% low, outside the weak regime. The [stored matrix test](binding-ligand-response.md) stays separate.

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L132-L214) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L408-L645) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L648-L712) · [Direct solve and conditioning test](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L715-L750) · [Basis for a weak direction](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L849-L976) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L1864-L1868) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L2180-L2277) · [Stored free-log sensitivity](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/reactions/rapid_binding.py#L1956-L2037) · [Inverse sum and weak-response bias](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingCommonMode.lean) · [Weak direction and rounding limit](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Prescribed logs and rational bounds](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_resolution.py#L17-L45) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/binding_common_mode.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-binding)

[Tested engine 1e8646121953](https://github.com/Eidosoma/Cells/commit/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Direct solve and conditioning test](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L689-L724) · [Basis for a weak direction](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L798-L909) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1305-L1309) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1621-L1718) · [Stored free-log sensitivity](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/laws/reactions/rapid_binding.py#L1397-L1478) · [Inverse sum and weak-response bias](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingCommonMode.lean) · [Weak direction and rounding limit](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Prescribed logs and rational bounds](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_resolution.py#L17-L45) · [Replay commands](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#d602-binding) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/binding_common_mode.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#d602-binding)

[Tested engine 8071067f5faf](https://github.com/Eidosoma/Cells/commit/8071067f5faf2246cec7756137bc9e4458604e80) · [Evidence checkpoint 09c4edfd6224](https://github.com/Eidosoma/Cells/commit/09c4edfd622424857ee93fb942042e921cabc311)

**Engine** `cells.binding.rapid_binding@1`

[Compensated log-weight arithmetic](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L129-L211) · [Relative weights and moments](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L405-L619) · [Conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L622-L686) · [Direct solve and conditioning test](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L689-L724) · [Basis for a weak direction](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L727-L838) · [Free and bound concentrations](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1234-L1238) · [Declared forms and held sets](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1511-L1608) · [Stored free-log sensitivity](https://github.com/Eidosoma/Cells/blob/747b7e3832dc03a47a08859cd6e25f32776fa56d/src/cells/laws/reactions/rapid_binding.py#L1326-L1407) · [Inverse sum and weak-response bias](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingCommonMode.lean) · [Weak direction and rounding limit](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Prescribed logs and rational bounds](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_resolution.py#L17-L45) · [Replay commands](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/docs/CPU_REPLAYS.md#binding-free-pool) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/checks/binding_common_mode.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f7e256ce7c2597fcd341c2755b40ad3f59569263/lean/PROGRESS.md#binding-common-mode)

[Tested engine 747b7e3832dc](https://github.com/Eidosoma/Cells/commit/747b7e3832dc03a47a08859cd6e25f32776fa56d) · [Evidence checkpoint f7e256ce7c25](https://github.com/Eidosoma/Cells/commit/f7e256ce7c2597fcd341c2755b40ad3f59569263)

## Biological evidence

**Open.** At matched free ligand levels and fixed binder amount, measure the response of both ligand totals to a common change in free logs, then the reciprocal response of the logs to calibrated changes in totals. The representation of a stored matrix is an implementation issue.

**Unit** mM per unit change in free logs

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

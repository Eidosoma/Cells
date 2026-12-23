<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Field increments preserve sampled stocks and ideal stage energy in exact arithmetic

With a uniform baseline, the partitioned sample, pending transfer, uptake and secretion parcels and signed ideal stage energy can all be expressed in increments. Nearest rounding of a restage difference can erase a small target on reconstruction. Storing the target directly avoids that reconstruction. At unit stock and volume, a log error equal to the negative of a nonzero stock change reverses the sign of the exact ideal energy difference.

## Assumptions

- Use one conserved quantity with normalized geometric weights and a positive partition scale. Amounts are in fmol and volumes in pL. The baseline is spatially uniform. The port reference stays fixed during an interval.
- The stage has positive initial and final stocks and fixed effective volume. Its ideal energy divided by RT is n (ln(n/V) − 1) with concentration expressed numerically in mM. The minimum at 1 mM is specific to this convention.
- The logarithm splits only for a positive baseline and an increment of magnitude at most half that baseline. The centered expression is an exact alternative near unit concentration.
- The rounding result models one nearest rounding on a locally uniform grid. The strict half-spacing bound avoids ties. It gives no error bound for a sequence of accumulated entries.
- The sign theorem takes the log error as a hypothesis. The centered expression is zero at unit concentration when the baseline lies between half and twice the numerical volume. Neither proof assumes a particular implementation of log.
- See the independent checks of [initial concentrations](explicit-field-baseline.md) and [two-voxel diffusion](two-voxel-decay.md).

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldIncrement.target_stock](../CellsProofs/Tissue/FieldIncrement.lean#L22)
- [CellsProofs.Tissue.FieldIncrement.partitioned_sample](../CellsProofs/Tissue/FieldIncrement.lean#L28)
- [CellsProofs.Tissue.FieldIncrement.unshared_target](../CellsProofs/Tissue/FieldIncrement.lean#L42)
- [CellsProofs.Tissue.FieldIncrement.pending_from_increments](../CellsProofs/Tissue/FieldIncrement.lean#L46)
- [CellsProofs.Tissue.FieldIncrement.parcel_return](../CellsProofs/Tissue/FieldIncrement.lean#L51)
- [CellsProofs.Tissue.FieldIncrement.guarded_log](../CellsProofs/Tissue/FieldIncrement.lean#L66)
- [CellsProofs.Tissue.FieldIncrement.zero_baseline](../CellsProofs/Tissue/FieldIncrement.lean#L80)
- [CellsProofs.Tissue.FieldIncrement.centered_log](../CellsProofs/Tissue/FieldIncrement.lean#L85)
- [CellsProofs.Tissue.FieldIncrement.stage_log](../CellsProofs/Tissue/FieldIncrement.lean#L93)
- [CellsProofs.Tissue.FieldIncrement.stage_energy](../CellsProofs/Tissue/FieldIncrement.lean#L102)
- [CellsProofs.Tissue.FieldIncrement.unit_minimum](../CellsProofs/Tissue/FieldIncrement.lean#L119)
- [CellsProofs.Tissue.FieldIncrement.booked_error](../CellsProofs/Tissue/FieldIncrement.lean#L132)
- [CellsProofs.Tissue.FieldIncrement.rounded_restage_loss](../CellsProofs/Tissue/FieldIncrement.lean#L140)
- [CellsProofs.Tissue.FieldIncrement.half_to_full_loss](../CellsProofs/Tissue/FieldIncrement.lean#L159)
- [CellsProofs.Tissue.FieldIncrement.unit_slope_error](../CellsProofs/Tissue/FieldIncrement.lean#L175)
- [CellsProofs.Tissue.FieldIncrement.centered_at_unit](../CellsProofs/Tissue/FieldIncrement.lean#L186)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Imported Cells relative entropy expansion](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean#L67) · [Imported Cells single-rounding bound](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/ChargeAnchor.lean#L11) · [Imported Mathlib Real.log_mul and Real.log_div](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Imported Mathlib klFun minimum and equality case](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145) · [Imported Mathlib round_sub_intCast and round_eq_zero_iff](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Round.lean#L73) · [Imported Mathlib Real.log_lt_sub_one_of_pos](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L242)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Moving ports preserve solute through split steps and division](moving-port-inventory.md)

## Numerical comparison

**Checked.** The published increment grid matched all 17 signed energy references per backend. The 2⁻⁴⁰ fmol transfer survived six steps over a 55,000 fmol baseline with zero energy residual. The host recorder accepted both storage modes. The uncentered control still reverses two near-unit signs per backend. [Original failure and repair](../PROGRESS.md#cell-growth-accounting)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Centered concentration logarithm](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L5330) · [Signed stage energy](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L5423) · [Partitioned return in increments](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L6558) · [Restaging increment ports](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L5740) · [Returning pending transfers](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L6007) · [Increment energy residual](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L6476) · [Initial frame in increment storage](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/records/continuum_replay.py#L2598) · [Recorder metadata](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_spatial_replay_recorder.py#L3440) · [Neutral exchange fixture](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_species_exchange.py#L300) · [Increment and energy identities](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/FieldIncrement.lean) · [Arithmetic controls and independent reference](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/field_increment.py) · [Moving footprints](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/moving_port_inventory.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/field_increment_native.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#d502-replays)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

**Engine**

[Logarithm of a positive ratio](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L131) · [Ideal mixing function](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/ideal_mixing.py#L29) · [Increment identities and rounding model](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/FieldIncrement.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/field_increment.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#d502-replays)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Open.** Measure the small change in donor stock and the corresponding field gain against a large background in the same interval. The choice of arithmetic is a separate numerical question.

**Unit** Solute amount in fmol and signed ideal free-energy change in pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

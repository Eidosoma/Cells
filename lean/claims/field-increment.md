<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Field increments preserve sampled stocks and ideal stage energy in exact arithmetic

With a uniform baseline, the partitioned sample, pending transfer, uptake and secretion parcels and signed ideal stage energy can all be expressed in increments. Nearest rounding of a restage difference can erase a small target on reconstruction. Storing the target directly avoids that reconstruction.

## Assumptions

- Use one conserved quantity with normalized geometric weights and a positive partition scale. Amounts are in fmol and volumes in pL. The baseline is spatially uniform. The port reference stays fixed during an interval.
- The stage has positive initial and final stocks and fixed effective volume. Its ideal energy divided by RT is n (ln(n/V) − 1) with concentration expressed numerically in mM. The minimum at 1 mM is specific to this convention.
- The logarithm splits only for a positive baseline and an increment of magnitude at most half that baseline. The centered expression is an exact alternative near unit concentration.
- The rounding result models one nearest rounding on a locally uniform grid. The strict half-spacing bound avoids ties. It gives no error bound for a sequence of accumulated entries.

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

Proof sources [Imported Cells relative entropy expansion](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean#L67) · [Imported Cells single-rounding bound](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/ChargeAnchor.lean#L11) · [Imported Mathlib Real.log_mul and Real.log_div](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Imported Mathlib klFun minimum and equality case](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145) · [Imported Mathlib round_sub_intCast and round_eq_zero_iff](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Round.lean#L73)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Changing active ports at division preserves total solute](moving-port-inventory.md)

## Numerical comparison

**Open.** The replay combines published log and mixing helpers with proposed increment formulas. Two single-step perturbations at 1 mM reversed the sign of a very small stage energy change using split logs. A centered log matched a 100-digit calculation on all seven cases in NumPy and compiled CPU JAX. The full increment-grid implementation and ledger remain open.

**Engine**

[Logarithm of a positive ratio](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/numerics/continuum_grid.py#L131) · [Ideal mixing function](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/numerics/ideal_mixing.py#L29) · [Increment identities and rounding model](https://github.com/Eidosoma/Cells/blob/5ba9abf44c3513c73a718dacf2a239a80626d947/lean/CellsProofs/Tissue/FieldIncrement.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5ba9abf44c3513c73a718dacf2a239a80626d947/lean/checks/field_increment.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5ba9abf44c3513c73a718dacf2a239a80626d947/lean/PROGRESS.md#field-increment)

[Tested engine 3e5d73939b75](https://github.com/Eidosoma/Cells/commit/3e5d73939b752fededc3cee89dc75f74eef877db) · [Evidence checkpoint 5ba9abf44c35](https://github.com/Eidosoma/Cells/commit/5ba9abf44c3513c73a718dacf2a239a80626d947)

## Biological evidence

**Open.** Measure the small change in donor stock and the corresponding field gain against a large background in the same interval. The choice of arithmetic is a separate numerical question.

**Unit** Solute amount in fmol and signed ideal free-energy change in pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

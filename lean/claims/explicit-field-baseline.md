<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Preserving an explicit trace concentration on initialization

Subtracting a supplied concentration baseline directly or via a spatial mean gives the same exact increment. Restoring the baseline amount and dividing by the voxel volume recovers the declared concentration.

## Assumptions

- Positive voxel volume. The increment and baseline use a common reference. The numerical comparison specifies a zero baseline explicitly.

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldObservations.explicit_baseline](../CellsProofs/Tissue/FieldObservations.lean#L68)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib positive-volume cancellation specialized locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Defs.lean#L178)

Uses [Field increments preserve sampled stocks and ideal stage energy in exact arithmetic](field-increment.md)

## Numerical comparison

**Checked.** D512 and D513 preserve 3 × 10⁻¹⁷ and 10⁻¹⁸ mM beside 1 mM in both storage modes with an explicit zero baseline. D508 rounded one trace up and refused the other.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Field fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_species_exchange.py#L300) · [Explicit baseline and fallback mean](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/continuum_field_exchange.py#L702) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint bcf328e22e6b](https://github.com/Eidosoma/Cells/commit/bcf328e22e6b771d319aae0f879741d3790577c3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Field fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_species_exchange.py#L300) · [Mean subtraction and baseline shift](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L699) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-explicit-field-baseline)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Calibrated initial concentration of a trace solute in adjacent equal-volume samples

**Unit** mM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

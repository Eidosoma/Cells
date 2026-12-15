<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A common log-weight shift preserves a Gaussian sample

Every normalized weight is strictly positive and unchanged by a common log-weight shift. Motion normal to a one-layer grid therefore preserves a Gaussian sample when the eligible voxels stay the same.

## Assumptions

- Finite nonempty set of eligible voxels, positive width, uniform layer height and a fixed field. Padded stencil entries are excluded.

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldObservations.shifted_weight](../CellsProofs/Tissue/FieldObservations.lean#L14)
- [CellsProofs.Tissue.FieldObservations.positive_weight](../CellsProofs/Tissue/FieldObservations.lean#L22)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Imported Mathlib exponential addition](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L199) · [Imported Mathlib cancellation of a common nonzero factor](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Units/Basic.lean#L317)

## Numerical comparison

**Failed.** At fixed x and y, moving from z = 25 to 1 µm in a 50 µm layer reduced the nonzero support from nine voxels to one on D508. NumPy and compiled CPU JAX sampled 1 mM instead of 2. Both storage modes reproduced the drop in trajectory checks.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Neutral field fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_species_exchange.py#L300) · [Gaussian footprint](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L1846) · [Normalization](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L1785) · [Port sample](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L1942) · [Host trajectory](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_pump_composite_writers.py#L759) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-gaussian-single-layer)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Local concentration sampled across the thickness of a field uniform along one axis

**Unit** mM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

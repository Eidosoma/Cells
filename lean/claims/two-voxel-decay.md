<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Two reflecting voxels have a known diffusion decay factor

Two Crank–Nicolson sweeps preserve the total and multiply the difference by ((1 − 2r)/(1 + 2r))². Fluxes of two forms with the same diffusivity add to the same sweep equation for total binder.

## Assumptions

- Two equal voxels, reflecting ends, no membrane transfer and a nonnegative sweep coefficient r. The binder forms have equal diffusivity. The transverse axes have one voxel each.

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldObservations.add_sweeps](../CellsProofs/Tissue/FieldObservations.lean#L80)
- [CellsProofs.Tissue.FieldObservations.sweep_mode](../CellsProofs/Tissue/FieldObservations.lean#L86)
- [CellsProofs.Tissue.FieldObservations.two_sweeps](../CellsProofs/Tissue/FieldObservations.lean#L94)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Local elimination of the sweep equations using Mathlib eq_div_iff](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Units/Basic.lean#L301)

Uses [Field increments preserve sampled stocks and ideal stage energy in exact arithmetic](field-increment.md)

## Numerical comparison

**Checked.** All eight cases on D512 and D513 recover the predicted 4/9 gain, including the buffered ±5 × 10⁻¹⁷ fmol pair that had excess residual gradient on D508.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Buffered fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_species_exchange.py#L2726) · [Neutral sweep](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/numerics/continuum_grid.py#L6481) · [Equal-diffusivity explicit increment](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/numerics/continuum_grid.py#L8510) · [Implicit buffered update](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/numerics/continuum_grid.py#L8549) · [Buffered face readout](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/numerics/continuum_grid.py#L8934) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint bcf328e22e6b](https://github.com/Eidosoma/Cells/commit/bcf328e22e6b771d319aae0f879741d3790577c3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Buffered fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_species_exchange.py#L2726) · [Neutral sweep](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L6346) · [Explicit buffered update](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L8242) · [Implicit buffered update](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L8308) · [Buffered face readout](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/continuum_grid.py#L8693) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-two-voxel-decay)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Time course of total binder and concentration contrast in two exchanging compartments

**Unit** fmol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

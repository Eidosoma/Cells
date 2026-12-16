<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Saved concentration must recover the amount at the current volume

A stored concentration agrees with current amount per volume exactly when multiplying by current volume recovers that amount. At fixed amount, using the starting volume creates a bias n(V₁ − V₀)/(V₀ V₁).

## Assumptions

- Positive starting and current volumes. The replay uses one active cell and a solute with constant inventory. Only the saved solute track is scored.

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldObservations.readback](../CellsProofs/Tissue/FieldObservations.lean#L58)
- [CellsProofs.Tissue.FieldObservations.stale_bias](../CellsProofs/Tissue/FieldObservations.lean#L61)

Proof sources [Mathlib eq_div_iff specialized locally to the saved inventory](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Units/Basic.lean#L301)

Uses [Solute amount and water volume determine concentration during swelling](fr65-turnover-volume.md)

## Numerical comparison

**Checked.** Both readbacks pass on D512 and D513. At 0.004 fmol the growing cell records 2, 4/3 and 1 mM. D508 kept 2 mM throughout. The D512 export still describes a constant-volume compartment in the metadata.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.cell_growth@1`, `cells.operator.continuum_field_exchange@1`

[Cell growth fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_pump_composite_writers.py#L258) · [Growth increment](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L1620) · [Current cell volume and active slots](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/records/continuum_replay.py#L2459) · [Final export](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/records/continuum_replay.py#L6208) · [Independent byte reader](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_spatial_replay_recorder.py#L994) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint bcf328e22e6b](https://github.com/Eidosoma/Cells/commit/bcf328e22e6b771d319aae0f879741d3790577c3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.cell_growth@1`, `cells.operator.continuum_field_exchange@1`

[Cell growth fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_pump_composite_writers.py#L258) · [Growth increment](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/cell_growth.py#L1272) · [Concentration denominator](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/records/continuum_replay.py#L2452) · [Final export](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/records/continuum_replay.py#L6177) · [Independent byte reader](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_spatial_replay_recorder.py#L994) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-growth-replay-concentration)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Simultaneous solute amount, cell water volume and independently calibrated concentration

**Unit** fmol, pL and mM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

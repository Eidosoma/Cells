<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Simultaneous returns can release heat at unchanged voxel stock

The staging free-energy change at each effective volume, summed over ports, equals the grid free-energy change plus nonnegative mixing heat. The heat of the untouched volume is shared among active ports in proportion to their allocations. Opposing transfers can restore the initial voxel stock and still release heat.

## Assumptions

- One ideal neutral solute, positive temperature, equal voxel volumes and positive starting and returned stocks at a single exchange boundary.
- Each port has fixed nonnegative geometric weights summing to one. Its stock and volume scale together. The total active allocation in each voxel is at most one. Inactive allocations stay in the untouched portion.
- Uptake draws stock proportionally. Secretion adds a common concentration increment across a port’s allocated volume. The exact-real proof uses the ideal free energy at these volumes.

## Lean proof

**Proved**

- [CellsProofs.Tissue.OverlappingFieldHeat.scaled_stage](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L22)
- [CellsProofs.Tissue.OverlappingFieldHeat.voxel_heat_nonneg](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L31)
- [CellsProofs.Tissue.OverlappingFieldHeat.voxel_heat_pos](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L38)
- [CellsProofs.Tissue.OverlappingFieldHeat.attributed_return](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L51)
- [CellsProofs.Tissue.OverlappingFieldHeat.voxel_energy_balance](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L57)
- [CellsProofs.Tissue.OverlappingFieldHeat.pre_energy_balance](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L85)
- [CellsProofs.Tissue.OverlappingFieldHeat.uptake_relative_le](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L93)
- [CellsProofs.Tissue.OverlappingFieldHeat.pre_heat_nonneg](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L101)
- [CellsProofs.Tissue.OverlappingFieldHeat.energy_balance](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L114)
- [CellsProofs.Tissue.OverlappingFieldHeat.energy_drop_nonneg](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L130)
- [CellsProofs.Tissue.OverlappingFieldHeat.active_allocation_cap](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L145)
- [CellsProofs.Tissue.OverlappingFieldHeat.counterflow_positive](../CellsProofs/Tissue/OverlappingFieldHeat.lean#L157)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib relative-entropy positivity and its equality condition, imported for each parcel](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145) · [Cells finite-volume relative energy and secretion contraction](../CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Cells bound on the full geometric allocation](../CellsProofs/Tissue/OverlappingFieldExchange.lean)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Finite field exchange conserves stock and releases the ideal mixing heat](continuum-field-exchange.md)

## Numerical comparison

**Open.** On the revised Phase 2a candidate, all 32 ordinary controls matched the per-port energies, with a maximum absolute residual of 8.33 × 10⁻¹⁷ pJ. All 12 trace-stock observations also passed. Their largest scaled port-heat error was 1.03 × 10⁻¹⁵ against a 440-digit reference. The earlier candidate underbooked one port’s heat by up to 19.94%. At 310 K the ordinary counterflow case restored exactly 1 fmol and released 0.337166 pJ. Replay on a landed multi-port engine is open.

**Reference calculation**

[Shared-voxel free-energy identity and heat attribution](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/CellsProofs/Tissue/OverlappingFieldHeat.lean) · [Rational allocation and voxel inventory reference](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/checks/overlapping_field_exchange.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/checks/overlapping_field_heat.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/PROGRESS.md#fr84-shared-heat)

[Evidence checkpoint 2f4bc9364b9c](https://github.com/Eidosoma/Cells/commit/2f4bc9364b9cefe98313ca4cfccb7862fea17384)

**Reference calculation**

[Heat ledger and attribution](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/CellsProofs/Tissue/OverlappingFieldHeat.lean) · [Independent free-energy reference and adapter](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/overlapping_field_heat.py) · [Rational volume and stock allocation](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/overlapping_field_exchange.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/overlapping_field_trace_heat.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/PROGRESS.md#fr84-trace-secretion)

[Evidence checkpoint f0b7267b386d](https://github.com/Eidosoma/Cells/commit/f0b7267b386d2f952adc7636d236f838960065f1)

## Biological evidence

**Open.** Heat and solute inventories for separately resolved sources and the receiving field during the same overlapping exchange.

**Unit** pJ and fmol over the same interval

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

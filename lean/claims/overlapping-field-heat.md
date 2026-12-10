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

**Checked.** On the published multi-port engine all 32 ordinary observations passed, with maximum absolute energy residual 8.33 × 10⁻¹⁷ pJ. All 12 trace-stock observations passed, with maximum scaled per-port heat error 1.03 × 10⁻¹⁵ against a 440-digit reference. At 310 K an opposing transfer restored 1 fmol and released 0.337166 pJ. An earlier candidate underbooked one port’s heat by up to 19.94%.

**Engine**

**Operators** `cells.operator.continuum_field_exchange@1`

[Native multi-port return and heat kernel](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/numerics/continuum_grid.py#L1190) · [Finite energy identity](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/CellsProofs/Tissue/OverlappingFieldHeat.lean) · [Rational stock and volume reference](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/overlapping_field_exchange.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/overlapping_field_heat.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/PROGRESS.md#fr84-landed-multiport)

[Tested engine f8d84c32ea94](https://github.com/Eidosoma/Cells/commit/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a) · [Evidence checkpoint f4024db9f204](https://github.com/Eidosoma/Cells/commit/f4024db9f204c852fce946d48ebac8f3f5502b8f)

**Engine**

**Operators** `cells.operator.continuum_field_exchange@1`

[Native multi-port return and heat kernel](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/numerics/continuum_grid.py#L1190) · [Free-energy reference and compiled adapter](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/overlapping_field_heat.py) · [Rational allocations](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/overlapping_field_exchange.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/overlapping_field_trace_heat.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/PROGRESS.md#fr84-landed-multiport)

[Tested engine f8d84c32ea94](https://github.com/Eidosoma/Cells/commit/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a) · [Evidence checkpoint f4024db9f204](https://github.com/Eidosoma/Cells/commit/f4024db9f204c852fce946d48ebac8f3f5502b8f)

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

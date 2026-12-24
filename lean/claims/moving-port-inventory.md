<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Moving ports preserve solute through split steps and division

A sampled port copies stock from the field. At a boundary count cells, other finite non-port nodes and the grid. During an interval subtract pending uptake, measured as sampled minus live stock. Returning the old footprints, splitting a mother and taking fresh samples preserves the corrected inventory up to net external supply. Splitting a tick around a motor reversal leaves its field date fixed. The change in the two-word restaging sum recovers signed debits after subtracting the slot change, up to rounding of the low-word additions.

## Assumptions

- Track one conserved species in fmol. Inner transfer is balanced between cells and their ports. Positive uptake increases cell inventory. Any other sources or sinks must be counted separately.
- The old active ports use fixed normalized footprints, positive sampled stocks and the simultaneous volume partition. Diffusion changes the grid total by the declared boundary supply.
- Division occurs after return and diffusion. The complementary daughter shares include equal and opposite carrier corrections. New active ports start with their live stock equal to their new sample. The exact identities allow a different finite set of ports after division.
- The accumulated debit identity follows one persistent slot. An inactive interval leaves its stock unchanged and books no transfer.
- Use a positive exchange stride and positive substep durations. Interior elapsed sums must be strictly below the tick span minus the end tolerance. The final sum must be within tolerance. The clock proof uses real sums with the span supplied by the caller.
- Express each stored increment in a common binary unit. Each TwoSum must preserve its exact sum across both words with no overflow or loss of the residual. The debit error vanishes if both low-word additions per update are exactly representable.

## Lean proof

**Proved**

- [CellsProofs.Tissue.MovingPortInventory.restage](../CellsProofs/Tissue/MovingPortInventory.lean#L24)
- [CellsProofs.Tissue.MovingPortInventory.subtract_pending_uptake](../CellsProofs/Tissue/MovingPortInventory.lean#L30)
- [CellsProofs.Tissue.MovingPortInventory.pending_balance](../CellsProofs/Tissue/MovingPortInventory.lean#L37)
- [CellsProofs.Tissue.MovingPortInventory.deposit_balance](../CellsProofs/Tissue/MovingPortInventory.lean#L49)
- [CellsProofs.Tissue.MovingPortInventory.split_and_resample](../CellsProofs/Tissue/MovingPortInventory.lean#L63)
- [CellsProofs.Tissue.MovingPortInventory.raw_sum_change](../CellsProofs/Tissue/MovingPortInventory.lean#L75)
- [CellsProofs.Tissue.MovingPortInventory.disjoint_activation](../CellsProofs/Tissue/MovingPortInventory.lean#L81)
- [CellsProofs.Tissue.MovingPortInventory.accumulated_debit](../CellsProofs/Tissue/MovingPortInventory.lean#L92)
- [CellsProofs.Tissue.FieldClock.event_margin](../CellsProofs/Tissue/FieldClock.lean#L36)
- [CellsProofs.Tissue.FieldClock.interior](../CellsProofs/Tissue/FieldClock.lean#L45)
- [CellsProofs.Tissue.FieldClock.no_relatch](../CellsProofs/Tissue/FieldClock.lean#L64)
- [CellsProofs.Tissue.FieldClock.complete](../CellsProofs/Tissue/FieldClock.lean#L79)
- [CellsProofs.Tissue.FieldClock.split_inventory](../CellsProofs/Tissue/FieldClock.lean#L100)
- [CellsProofs.Tissue.FieldClock.combine_error](../CellsProofs/Tissue/FieldClock.lean#L130)
- [CellsProofs.Tissue.FieldClock.exact_carry](../CellsProofs/Tissue/FieldClock.lean#L136)
- [CellsProofs.Tissue.FieldClock.debit_error](../CellsProofs/Tissue/FieldClock.lean#L144)
- [CellsProofs.Tissue.FieldClock.debit_bound](../CellsProofs/Tissue/FieldClock.lean#L165)
- [CellsProofs.Tissue.FieldClock.lost_word](../CellsProofs/Tissue/FieldClock.lean#L176)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Imported Cells simultaneous return balance](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean#L160) · [Imported Cells daughter species balance](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/DivisionBridge.lean#L27) · [Imported Mathlib Finset.sum_range_sub for the cumulative restage ledger](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L863) · [Imported Mathlib Finset.sum_range_sub' for successive signed transfers](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L867) · [Imported Mathlib Finset.abs_sum_le_sum_abs for the debit error bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234) · [Imported Cells binary grid and TwoSum contract, specialized locally to signed restaging](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/lean/CellsProofs/Chemistry/GardCache.lean#L27)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Charge carriers reconcile daughter volume and membrane shares at division](isopotential-division.md)

## Numerical comparison

**Checked.** D552 reproduced all 60 split-step comparisons on CPU. Discarding the saved low words still exposed opposite errors of 2⁻⁵⁶ fmol per port.

On D542 all 60 field dates matched with split and unsplit steps at fixed net transfers. Erasing both corrections during contact produced opposite per-port debit errors of 2⁻⁵⁶ fmol with zero total error. The separate compiled live motor reversal and restart passed. On six prescribed transfer steps the published neutral operator closed exactly in NumPy and compiled CPU JAX. Adding pending uptake with the wrong sign gave errors of +0.25 and −0.125 fmol. In separate kernel calls with zero transfer, the physical grid stayed at 4 fmol when a second disjoint port was sampled. Counting the copies increased the apparent total from 6 to 8 fmol. The integrated division event remains untested.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Scheduler tolerance](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/execution/grid.py#L54) · [Tick duration](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L2828) · [Substep check](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L2844) · [Total storage](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L3336) · [Increment storage](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L7221) · [Per-port debit residual](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L7816) · [Two-word addition](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/compensated_sum.py#L126) · [Host fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L300) · [Field clock and debit proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/FieldClock.lean) · [Original two-port fixture](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/moving_port_inventory.py#L53) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/field_clock.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Scheduler exclusion band](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/execution/grid.py#L54) · [Field tick span and duration check](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L2820) · [Start of the exchange interval](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L3160) · [Total storage and tick completion](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L3328) · [Increment storage and tick completion](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L7190) · [Two-word addition](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/numerics/compensated_sum.py#L126) · [Stored change in total mode](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L3236) · [Stored change in increment mode](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L6772) · [Per-port debit residual](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/operators/continuum_field_exchange.py#L7785) · [Two-port fixture inputs](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/tests/unit/test_species_exchange.py#L300) · [Compiled live reversal and restart](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/tests/unit/test_rotary_load_restart_part6.py#L882) · [Field clock and debit proofs](https://github.com/Eidosoma/Cells/blob/c6aa355d0c2cb38286b0e5d9bd0bca5660420fe3/lean/CellsProofs/Tissue/FieldClock.lean) · [Original two-port fixture](https://github.com/Eidosoma/Cells/blob/c6aa355d0c2cb38286b0e5d9bd0bca5660420fe3/lean/checks/moving_port_inventory.py#L53) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c6aa355d0c2cb38286b0e5d9bd0bca5660420fe3/lean/checks/field_clock.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c6aa355d0c2cb38286b0e5d9bd0bca5660420fe3/lean/PROGRESS.md#d540-field-clock)

[Tested engine 2b3d1fb7b144](https://github.com/Eidosoma/Cells/commit/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42) · [Evidence checkpoint c6aa355d0c2c](https://github.com/Eidosoma/Cells/commit/c6aa355d0c2cb38286b0e5d9bd0bca5660420fe3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Sampling the active footprints](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L2237) · [Simultaneous grid return](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L2246) · [Interval restaging](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L2584) · [Sign and timing of pending uptake](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L2740) · [Field material and debit ledgers](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L3217) · [Neutral exchange fixture](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_species_exchange.py#L300) · [Inventory identities](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/MovingPortInventory.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/moving_port_inventory.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#d502-replays)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Open.** Measure the mother, both daughters and the surrounding solute inventory across one division with tracked boundary supply.

**Unit** Amount of the same solute in each region, in fmol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

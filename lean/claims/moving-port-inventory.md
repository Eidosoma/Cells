<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Changing active ports at division preserves total solute

A sampled port copies stock from the field. At a boundary count cells, other finite non-port nodes and the grid. During an interval subtract pending uptake, measured as sampled minus live stock. Returning the old footprints, splitting a mother and taking fresh samples preserves the corrected inventory up to net external supply.

## Assumptions

- Track one conserved species in fmol. Inner transfer is balanced between cells and their ports. Positive uptake increases cell inventory. Any other sources or sinks must be counted separately.
- The old active ports use fixed normalized footprints, positive sampled stocks and the simultaneous volume partition. Diffusion changes the grid total by the declared boundary supply.
- Division occurs after return and diffusion. The complementary daughter shares include equal and opposite carrier corrections. New active ports start with their live stock equal to their new sample. The exact identities allow a different finite set of ports after division.
- The accumulated debit identity follows one persistent slot. An inactive interval leaves its stock unchanged and books no transfer.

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

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Imported Cells simultaneous return balance](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean#L160) · [Imported Cells daughter species balance](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/lean/CellsProofs/Tissue/DivisionBridge.lean#L27) · [Imported Mathlib Finset.sum_range_sub for the cumulative restage ledger](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L863)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Charge carriers reconcile daughter volume and membrane shares at division](isopotential-division.md)

## Numerical comparison

**Checked.** On six prescribed transfer steps the published neutral operator closed exactly in NumPy and compiled CPU JAX. Adding pending uptake with the wrong sign gave errors of +0.25 and −0.125 fmol. In separate kernel calls with zero transfer, the physical grid stayed at 4 fmol when a second disjoint port was sampled. Counting the copies increased the apparent total from 6 to 8 fmol. The integrated division event remains untested.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Sampling the active footprints](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/numerics/continuum_grid.py#L2237) · [Simultaneous grid return](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/numerics/continuum_grid.py#L2246) · [Interval restaging](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/operators/continuum_field_exchange.py#L2435) · [Sign and timing of pending uptake](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/operators/continuum_field_exchange.py#L2591) · [Field material and debit ledgers](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/src/cells/operators/continuum_field_exchange.py#L3069) · [Neutral exchange fixture](https://github.com/Eidosoma/Cells/blob/3e5d73939b752fededc3cee89dc75f74eef877db/tests/unit/test_species_exchange.py#L300) · [Inventory identities](https://github.com/Eidosoma/Cells/blob/5ba9abf44c3513c73a718dacf2a239a80626d947/lean/CellsProofs/Tissue/MovingPortInventory.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5ba9abf44c3513c73a718dacf2a239a80626d947/lean/checks/moving_port_inventory.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5ba9abf44c3513c73a718dacf2a239a80626d947/lean/PROGRESS.md#moving-port-inventory)

[Tested engine 3e5d73939b75](https://github.com/Eidosoma/Cells/commit/3e5d73939b752fededc3cee89dc75f74eef877db) · [Evidence checkpoint 5ba9abf44c35](https://github.com/Eidosoma/Cells/commit/5ba9abf44c3513c73a718dacf2a239a80626d947)

## Biological evidence

**Open.** Measure the mother, both daughters and the surrounding solute inventory across one division with tracked boundary supply.

**Unit** Amount of the same solute in each region, in fmol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

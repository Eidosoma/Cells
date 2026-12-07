<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Both daughters preserve a shared finite inventory and each split records two births

Every committed prefix retains the initial material count across the bath and all slots. From one founder, the life table contains one plus twice the number of completed splits, including descendants that have already died.

## Assumptions

- Track one conserved unit per marked molecule. This may be an individual species in the absence of conversion, or a moiety carried by both forms of an interconversion. External supply and discard are absent.
- A transfer moves one marked unit between an active slot and the common finite bath. A split writes complementary daughter counts into the parent slot and one distinct empty slot. Extinction closes a slot after its last material leaves.
- The proof takes the realised ranks and quota as inputs. It applies to committed prefixes, including the prefix saved when no daughter slot is available. The life count includes the founder and each recorded birth.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BranchingDivision.split_inventory](../CellsProofs/Chemistry/BranchingDivision.lean#L55)
- [CellsProofs.Chemistry.BranchingDivision.step_accounts](../CellsProofs/Chemistry/BranchingDivision.lean#L64)
- [CellsProofs.Chemistry.BranchingDivision.history_inventory_and_lives](../CellsProofs/Chemistry/BranchingDivision.lean#L77)

Direct proof subject `cells.operator.size_threshold_division@1`

Proof sources [Imported Mathlib finite-sum update at an occupied index](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Piecewise.lean#L229) · [Cells ranked partition and complementary daughter inventories](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/lean/CellsProofs/Chemistry/LineageFission.lean#L42) · [Cells single-bath transfer inventory](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/lean/CellsProofs/Chemistry/SharedPool.lean#L24)

Uses [A size-triggered division preserves each membrane species across both daughter records](size-threshold-division.md) · [Vesicles withdrawing from a finite shared bath conserve each species across the population](shared-pool-inventory.md)

## Numerical comparison

**Checked.** The compiled growth run kept all 43 material units and recorded 21 lives at 10 splits. The loss run retained all 47 lives at 23 splits, including 24 extinctions. The one-slot run stopped after five events with one life and zero splits. All three ledgers closed.

**Engine** `cells.model.assembly_lineages@2`, `cells.reaction.stochastic_mass_action@1`, `cells.free_energy.ideal_mixing@1`

**Operators** `cells.operator.size_threshold_division@1`

[Ranked membrane partition](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/src/cells/models/assembly_lineages_v2/size_division.py#L306) · [Both-daughter event history](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/src/cells/models/assembly_lineages_v2/size_division.py#L549) · [Growth, extinction and slot exhaustion](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/tests/unit/test_assembly_lineages_v2_size_division.py#L284) · [Lean proof](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/CellsProofs/Chemistry/BranchingDivision.lean) · [Complementary daughter counts](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/CellsProofs/Chemistry/LineageFission.lean) · [Single-bath transfer counts](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/CellsProofs/Chemistry/SharedPool.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/tests/unit/test_assembly_lineages_v2_size_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/PROGRESS.md#both-daughter-inventory)

[Tested engine 850707327ed7](https://github.com/Eidosoma/Cells/commit/850707327ed7050ce68f3d2e9e920027523b2c6e) · [Evidence checkpoint 2219db61e2e6](https://github.com/Eidosoma/Cells/commit/2219db61e2e63b26c27df4e4b39242d138e5021e)

## Biological evidence

**Open.** One finite bath and both daughter inventories by species through repeated fission and extinction, retaining the extinct descendants in the record.

The paired daughter diameters already recorded for mechanical liposome division constrain geometry. They leave the shared-bath molecular inventory and multigeneration life count open. [Paired diameter measurements](https://doi.org/10.1021/acsnano.7b08411)

**Unit** Molecule counts, splits and lives

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

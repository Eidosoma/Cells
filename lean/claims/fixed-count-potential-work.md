<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A scheduled potential change books the energy jump at fixed counts

An external potential change at fixed molecule counts contributes work equal to the sum, over places, of count times change in external potential. Count-dependent terms in the free energy cancel.

## Assumptions

- Places are finite, counts are unchanged during the instantaneous switch and potentials use kBT per molecule. The scheduled contribution is additive at each place. Binding events before or after the switch have their own bookings.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.AssemblyMixing.potential_change_work](../CellsProofs/Chemistry/AssemblyMixing.lean#L22)

Direct proof subject `cells.operator.potential_change@1`

Proof sources [Mathlib finite-sum subtraction, imported via the additive version of prod_div_distrib](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L594)

## Numerical comparison

**Checked.** Three controls passed, covering work reconstructed at the held counts, opposite work on reversal in a frozen world, and detection of incorrect bookings. The shared fixture ran 2,568 lanes.

**Engine** `cells.model.assembly_lineages@2`

**Operators** `cells.operator.potential_change@1`

[Work at held counts](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/potential_change.py#L191) · [Trajectory, control and planted defects](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_assembly_lineages_v2_ledger.py#L286) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_assembly_lineages_v2_ledger.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr60-potential-work)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

## Biological evidence

**Open.** Externally imposed energy shifts and populations at the instant of a switch, with independent work measurements.

**Unit** kBT

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

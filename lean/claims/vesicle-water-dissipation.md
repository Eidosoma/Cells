<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Vesicle water flow dissipates the net osmotic and Laplace pressure drive

Water enters the lumen in proportion to the inside-minus-outside osmotic pressure less the Laplace pressure. Multiplying that inward flow by its driving pressure gives nonnegative dissipation.

## Assumptions

- The projected area and hydraulic permeability are nonnegative and kBT is positive. Bath pressure is the reference. The result applies between discrete events.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.VesicleMechanics.water_dissipation](../CellsProofs/Chemistry/VesicleMechanics.lean#L36)

Direct proof subject `cells.assembly_mechanics.permeating_lumen@1`

Proof sources [Mathlib nonnegativity of a real square, specialized to the energy](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L685) · [Cells hydraulic law specialized to the bath and lumen potentials](../CellsProofs/Transport/OsmoticWater.lean#L69)

## Numerical comparison

**Checked.** The closed swelling and open-pore worlds passed their independent trajectory comparisons, including the water volume books.

**Engine** `cells.model.assembly_lineages@2`, `cells.assembly_mechanics.area_elasticity@1`, `cells.assembly_mechanics.permeating_lumen@1`

[One-sided area elasticity](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/area_elasticity.py#L92) · [Osmotic and Laplace pressures, flow and heat](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/permeating_lumen.py#L139) · [Independent solution and engine swelling world](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_assembly_lineages_v2_permeating_lumen.py#L194) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_assembly_lineages_v2_permeating_lumen.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr39-vesicle-mechanics)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

**Engine** `cells.model.assembly_lineages@2`, `cells.assembly_mechanics.area_elasticity@1`, `cells.assembly_mechanics.permeating_lumen@1`, `cells.assembly_mechanics.pore_episode@1`

[Pore conductance and cargo flux](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/pore_episode.py#L159) · [Convective and diffusive cargo rates](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/rate_equations.py#L1102) · [Compiled episode and independent trajectory](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_assembly_lineages_v2_pore_episode.py#L228) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_assembly_lineages_v2_pore_episode.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr39-vesicle-mechanics)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

## Biological evidence

**Open.** Water flow, osmotic pressure difference and membrane tension measured simultaneously in a vesicle.

Two intact-vesicle preparations support the direction of osmotic deflation. They leave the dissipated power for an individual trajectory unresolved. [Two-lab comparison](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/lean/WET_LAB_EVIDENCE.md#pair-vesicle-deflation-direction)

**Unit** m³/s, Pa and kBT/s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

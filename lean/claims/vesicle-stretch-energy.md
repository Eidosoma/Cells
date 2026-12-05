<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Vesicle tension and stretch energy vanish on the slack side

For area strain α the tension is K max(0, α), and twice the thermal energy times the dimensionless stretch energy is the reference area times the positive strain times that tension. Stretch energy is nonnegative and is zero for α ≤ 0.

## Assumptions

- The reference area and thermal energy are positive and the area modulus K is nonnegative. Strain uses the projected membrane area divided by the reference area, minus one.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.VesicleMechanics.tension_energy](../CellsProofs/Chemistry/VesicleMechanics.lean#L19)
- [CellsProofs.Chemistry.VesicleMechanics.floppy](../CellsProofs/Chemistry/VesicleMechanics.lean#L25)
- [CellsProofs.Chemistry.VesicleMechanics.stretch_nonneg](../CellsProofs/Chemistry/VesicleMechanics.lean#L29)

Direct proof subject `cells.assembly_mechanics.area_elasticity@1`

Proof sources [Mathlib nonnegativity of a real square, specialized to the energy](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L685)

## Numerical comparison

**Checked.** The compiled swelling world reached its tension endpoint and its released volume agreed with the independent trajectory. The separate open-pore trajectory checked the area term with the pore open.

**Engine** `cells.model.assembly_lineages@2`, `cells.assembly_mechanics.area_elasticity@1`, `cells.assembly_mechanics.permeating_lumen@1`

[One-sided area elasticity](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/area_elasticity.py#L92) · [Osmotic and Laplace pressures, flow and heat](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/permeating_lumen.py#L139) · [Independent solution and engine swelling world](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_assembly_lineages_v2_permeating_lumen.py#L194) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_assembly_lineages_v2_permeating_lumen.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr39-vesicle-mechanics)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

**Engine** `cells.model.assembly_lineages@2`, `cells.assembly_mechanics.area_elasticity@1`, `cells.assembly_mechanics.permeating_lumen@1`, `cells.assembly_mechanics.pore_episode@1`

[Pore conductance and cargo flux](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/pore_episode.py#L159) · [Convective and diffusive cargo rates](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/rate_equations.py#L1102) · [Compiled episode and independent trajectory](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_assembly_lineages_v2_pore_episode.py#L228) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_assembly_lineages_v2_pore_episode.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr39-vesicle-mechanics)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

## Biological evidence

**Open.** Tension and projected area measured together, with an independently estimated relaxed area and modulus for the same membrane.

Swelling measurements already constrain positive strain beyond the optically resting radius. A preparation-specific modulus is a separate input. [Vesicle swelling measurements](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/lean/WET_LAB_EVIDENCE.md#pair-vesicle-resting-radius-cap)

**Unit** N/m, m² and kBT

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

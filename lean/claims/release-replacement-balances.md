<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Residue and energy accounts at producer replacement

When a departing occupant takes its unfinished chains and attached RNA and a newcomer starts with both empty, recording those exports preserves the residue account. With row and chain standard energies included, the endpoint energy account closes with zero heat assigned to the event. Successive differences of a cumulative counter recover its total change.

## Assumptions

- A stage j complex holds j r residues, a completed product holds m r, and all extents update the same cumulative counters through the last step of the departing occupant.
- Reconstruct incoming and outgoing rows’ mixing and standard energies from the exchanged amounts. Unfinished and attached residues leave at the chain’s standard energy per residue. Reading an individual generation requires both its counter endpoints.
- For the row energy conversion, amounts, fixed cell volume and standard concentration are positive. The numerical replay uses a single neutral gene unit without extracellular RNA transfer.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.TerminalRelease.replacement_residue_step](../CellsProofs/Chemistry/TerminalRelease.lean#L69)
- [CellsProofs.Chemistry.TerminalRelease.replacement_energy](../CellsProofs/Chemistry/TerminalRelease.lean#L80)
- [CellsProofs.Chemistry.TerminalRelease.generation_counter](../CellsProofs/Chemistry/TerminalRelease.lean#L91)
- [CellsProofs.Chemistry.ReleaseEnergy.row_reference](../CellsProofs/Chemistry/ReleaseEnergy.lean#L98)
- [CellsProofs.Chemistry.ReleaseEnergy.replacement_rows](../CellsProofs/Chemistry/ReleaseEnergy.lean#L110)

Direct proof subject `cells.operator.templated_polymerisation@1`, `cells.operator.scheduled_cell_replacement@1`

Proof sources [FR-38 amendment S, event inventory and energy](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1499) · [Mathlib finite telescoping sum, imported as Finset.sum_range_sub](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L862-L865) · [Mathlib Real.log_mul and Real.log_div, specialized locally to the change of concentration reference](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125-L129)

Uses [Stage exits account for residues in unfinished, terminally held and detached chains](polymerisation-residues.md) · [Simultaneous replacement books the old and arriving species, charge and electrical work](scheduled-cell-replacement.md)

## Numerical comparison

**Checked.** On D513 both machine-return policies passed two successive replacements each. NumPy and compiled CPU JAX gave event energy residuals below 6.60 × 10⁻¹⁵ pJ with no event heat. Across 182 saved states the residue residual stayed below 1.17 × 10⁻¹⁹ fmol and the energy residual below 1.22 × 10⁻¹⁴ pJ. [Results and planted faults](../PROGRESS.md#fr38-replacement-energy) · In the separate restart comparison, all 65 state fields matched byte for byte at four times after a disk checkpoint with occupied stages and hold, for both policies. The earlier replay checked 40 fields. The [producer-labelled replay](producer-replacement-rna.md) checks material and identity. The Item 5 host comparison preserved full and resumed histories byte for byte.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.templated_polymerisation@1`, `cells.operator.scheduled_cell_replacement@1`

[Event inventory and energy account](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1499) · [R1 release world](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/validation/gene_regulation/worlds.py#L567) · [Declared physical constants](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/validation/gene_regulation/sheet_check.py#L86) · [Short trajectory](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/validation/gene_regulation/kernel.py#L37) · [Templates and replacement schedule](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/validation/tissue/secreted_species_fixtures.py#L280) · [Event controls](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/definitions/pump_composite_spec.py#L654) · [Compiled trajectory](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/execution/runner.py#L487) · [Event order](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/models/pump_composite.py#L2184) · [Row exchange and mixing work](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_replacement.py#L278) · [Chemical energy reference](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/models/pump_composite_adapter.py#L964) · [Chains, holds and birth counters](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/templated_polymerisation.py#L2008) · [Shifted standard energies](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/templated_polymerisation.py#L2533) · [Observation schedule](https://github.com/Eidosoma/Cells/blob/a37f364328fd65da6a9f37b554a5641c0780a5d8/lean/checks/terminal_release.py#L21) · [Decimal ideal energy](https://github.com/Eidosoma/Cells/blob/a37f364328fd65da6a9f37b554a5641c0780a5d8/lean/checks/release_energy.py#L15) · [Event identities](https://github.com/Eidosoma/Cells/blob/a37f364328fd65da6a9f37b554a5641c0780a5d8/lean/CellsProofs/Chemistry/TerminalRelease.lean#L69) · [Concentration conversion](https://github.com/Eidosoma/Cells/blob/a37f364328fd65da6a9f37b554a5641c0780a5d8/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/a37f364328fd65da6a9f37b554a5641c0780a5d8/lean/checks/release_replacement.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/a37f364328fd65da6a9f37b554a5641c0780a5d8/lean/PROGRESS.md#fr38-replacement-energy)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint a37f364328fd](https://github.com/Eidosoma/Cells/commit/a37f364328fd65da6a9f37b554a5641c0780a5d8)

**Engine** `resolved_pump_composite@1`, `resolved_pump_tissue@3`

**Operators** `cells.templated_polymerisation@1`

[Unlabelled release world](https://github.com/Eidosoma/Cells/blob/2263d11ce5099fca1e58b9285ff4d302bb829fdf/validation/gene_regulation/worlds.py#L519) · [Initial rates and copy scale](https://github.com/Eidosoma/Cells/blob/2263d11ce5099fca1e58b9285ff4d302bb829fdf/validation/gene_regulation/sheet_check.py) · [Checkpoint at an accepted step](https://github.com/Eidosoma/Cells/blob/2263d11ce5099fca1e58b9285ff4d302bb829fdf/src/cells/execution/runner.py#L362) · [Snapshot writing and reading](https://github.com/Eidosoma/Cells/blob/2263d11ce5099fca1e58b9285ff4d302bb829fdf/src/cells/records/io.py#L86) · [RNA and machine ledgers](https://github.com/Eidosoma/Cells/blob/2263d11ce5099fca1e58b9285ff4d302bb829fdf/src/cells/operators/templated_polymerisation.py#L1993) · [Tagged replacement identities](https://github.com/Eidosoma/Cells/blob/2263d11ce5099fca1e58b9285ff4d302bb829fdf/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1499) · [Short observation schedule](https://github.com/Eidosoma/Cells/blob/7c9feb549f00f58432dfc0ac3e8567a289c61255/lean/checks/terminal_release.py) · [Conditional event proofs](https://github.com/Eidosoma/Cells/blob/7c9feb549f00f58432dfc0ac3e8567a289c61255/lean/CellsProofs/Chemistry/TerminalRelease.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/7c9feb549f00f58432dfc0ac3e8567a289c61255/lean/checks/release_restart.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/7c9feb549f00f58432dfc0ac3e8567a289c61255/lean/PROGRESS.md#fr38-retention-window-repair)

[Tested engine 2263d11ce509](https://github.com/Eidosoma/Cells/commit/2263d11ce5099fca1e58b9285ff4d302bb829fdf) · [Evidence checkpoint 7c9feb549f00](https://github.com/Eidosoma/Cells/commit/7c9feb549f00f58432dfc0ac3e8567a289c61255)

**Engine** `resolved_pump_composite@1`, `resolved_pump_tissue@3`

**Operators** `cells.templated_polymerisation@1`

[Unlabelled release world](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/validation/gene_regulation/worlds.py#L519) · [Initial rates and copy scale](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/validation/gene_regulation/sheet_check.py) · [Checkpoint at an accepted step](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/src/cells/execution/runner.py#L362) · [Snapshot writing and reading](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/src/cells/records/io.py#L86) · [RNA and machine ledgers](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/src/cells/operators/templated_polymerisation.py#L1993) · [Tagged replacement identities](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1499) · [Short observation schedule](https://github.com/Eidosoma/Cells/blob/ddd2dbd0dc2b01bc7f2db3715ccef4c229e23ae2/lean/checks/terminal_release.py) · [Conditional event proofs](https://github.com/Eidosoma/Cells/blob/ddd2dbd0dc2b01bc7f2db3715ccef4c229e23ae2/lean/CellsProofs/Chemistry/TerminalRelease.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ddd2dbd0dc2b01bc7f2db3715ccef4c229e23ae2/lean/checks/release_restart.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ddd2dbd0dc2b01bc7f2db3715ccef4c229e23ae2/lean/PROGRESS.md#fr38-replacement-restart)

[Tested engine 5ef761505f2d](https://github.com/Eidosoma/Cells/commit/5ef761505f2dbd48c35e36a2caee391e1f7d9394) · [Evidence checkpoint ddd2dbd0dc2b](https://github.com/Eidosoma/Cells/commit/ddd2dbd0dc2b01bc7f2db3715ccef4c229e23ae2)

**Reference calculation**

[Per-producer counters and replacement balance](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1483-L1515) · [Division of the event reports between the two owners](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1773-L1787) · [Cells writes the numerical state and clock to its checkpoint](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/src/cells/records/io.py#L86) · [Reference copy-to-fmol conversion](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/validation/gene_regulation/sheet_check.py#L96) · [Exact per-producer balance and label partition](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/lean/CellsProofs/Chemistry/ProducerReplacement.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/lean/checks/producer_replacement.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/36f778812782bc352a9fe3666c579b85bc87ca28/lean/PROGRESS.md#fr38-producer-replacement)

[Evidence checkpoint 36f778812782](https://github.com/Eidosoma/Cells/commit/36f778812782bc352a9fe3666c579b85bc87ca28)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.model.resolved_pump_tissue@3`

**Operators** `cells.operator.templated_polymerisation@1`, `cells.operator.neutral_arrival_labels@1`

[Model history and restart](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/execution/runner.py#L469) · [Window history and observation selection](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/execution/windows.py#L244) · [State collection](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/validation/gene_regulation/engine_run.py#L220) · [Release observables](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/validation/gene_regulation/engine_run.py#L327) · [Archive byte comparison](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/validation/tissue/composite_crossrev.py#L699) · [Three release-window worlds](https://github.com/Eidosoma/Cells/blob/ffdbd39e57997664d43b33b28d6d7ba21f0e11de/lean/checks/arrival_windows.py) · [Disk checkpoints under both machine-return policies](https://github.com/Eidosoma/Cells/blob/ffdbd39e57997664d43b33b28d6d7ba21f0e11de/lean/checks/release_restart.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ffdbd39e57997664d43b33b28d6d7ba21f0e11de/lean/checks/release_history_arrays.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ffdbd39e57997664d43b33b28d6d7ba21f0e11de/lean/PROGRESS.md#item5-release-history)

[Tested engine a028a1385a7a](https://github.com/Eidosoma/Cells/commit/a028a1385a7ad81a146d6fe6b5976e0c64b42227) · [Evidence checkpoint ffdbd39e5799](https://github.com/Eidosoma/Cells/commit/ffdbd39e57997664d43b33b28d6d7ba21f0e11de)

## Biological evidence

**Open.** The template swap specifies which material leaves a simulated slot. Comparing it with biological inheritance would require a specified physical replacement process and measured outgoing and incoming material.

**Unit** fmol of residues and pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A sparse bound on passive reaction relaxation at equilibrium

For each nonzero real equilibrium mode of the passive network, the relaxation rate is nonnegative and bounded by the smaller of the trace and the largest species-row estimate. SSPRK(3,3) preserves neutral modes and contracts positive modes when the scaled rate is at most one and the step is positive. For a linear pair with equal coefficients, the integrated forward amount minus the reverse amount equals the signed extent. It is positive for A > B on the admitted positive step interval.

## Assumptions

- Effective stocks are positive, equilibrium one-way turnovers are nonnegative, and the perturbation satisfies the stoichiometric equilibrium eigen-equations.
- The derivative of the rate prefactor cancels at zero affinity. The finite-step claim is about the equilibrium linearization.
- The explicit extent uses a single A ⇌ B reaction with equal first-order coefficients. Strict positivity requires A > B and 0 < 2c ≤ 1, where c is the half-step times the coefficient.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ReactionSpectralBound.trace_energy_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L42)
- [CellsProofs.Chemistry.ReactionSpectralBound.row_energy_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L51)
- [CellsProofs.Chemistry.ReactionSpectralBound.mode_energy](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L72)
- [CellsProofs.Chemistry.ReactionSpectralBound.rho_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L93)
- [CellsProofs.Chemistry.ReactionSpectralBound.ssprk_gain](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L115)
- [CellsProofs.Chemistry.ReactionSpectralBound.linear_pair_extent](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L131)
- [CellsProofs.Chemistry.ReactionSpectralBound.linear_pair_extent_pos](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L147)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Imported Mathlib finite Cauchy–Schwarz inequality, specialized to the stock and absolute stoichiometric weights](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Ring/Finset.lean#L182) · [Cells specializes the local SSPRK gain and proves the two-species extent by polynomial arithmetic](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L115)

Uses [A saturable passive reaction keeps its Haldane equilibrium and flux direction](saturable-reaction-balance.md)

## Numerical comparison

**Checked.** The D563 spectrum and rate output matched D556 exactly. On D556 the equilibrium spectrum and admission at hρ = 0.2 matched the D552 baseline. The five-mode range check remains pinned to D552.

On D552 the dense Jacobian, step-scaled spectrum and all seven admission and six transfer cases passed. The range driver covered five CPU execution modes. The complete composite runs below were last checked on D499.

The five-route Jacobian matched the dense reference. After D499 both CPU backends admitted the previously refused hρ = 0.2 step. All five execution modes matched seven admission and six transfer cases, including refusal at hρ = 4 and a positive 5 × 10⁻¹⁹ fmol transfer. Five complete one-tick runs gave the expected decisions and amounts.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Rates](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5637) · [Spectral bound](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5957) · [Stage heat](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L6104) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/tissue/species_reactions_fixtures.py#L50) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_species_reactions_halfstep.py#L60) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed net from complete turnovers](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5671) · [Step-scaled spectrum](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5833) · [Mixed-node share and stage fallback](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L6196) · [Four-species counterexample](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L1466) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d556-pressure)

[Tested engine 14952fb602e7](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed net from complete turnovers](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5637) · [Step-scaled spectrum](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5799) · [Mixed-node share and stage fallback](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L6154) · [Four-species counterexample](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L1466) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[One-way rates](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5623) · [Step-scaled rate per stock](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5731) · [Admission](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5828) · [Integrated extent and heat](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5944) · [Gross amounts](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L6418) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/tissue/species_reactions_fixtures.py#L50) · [Equilibrium bound and signed extent](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Rate and layout helpers](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Rate cases](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction_range.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Signed net from the complete turnovers](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2867) · [Step-scaled spectral bound](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3031) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3324) · [Net rate and equilibrium derivative controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L816) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L1466) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Step-scaled rate over stock](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2963) · [Compiled stage admission](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3060) · [Signed extent and stage heat](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3144) · [One-way amounts](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3517) · [Composite runner](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/execution/runner.py#L469) · [Host overflow controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L1007) · [Compiled regression controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_composition.py#L1223) · [Reaction layout fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Equilibrium bound and signed extent](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Rate and layout helpers](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Rate cases](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction_range.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Compiled reversible rate and complete turnovers](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2724) · [Sparse equilibrium bound and stage admission](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2885) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L3110) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/tests/unit/test_species_reactions_halfstep.py#L1466) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr89-saturable-kinetics)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** The stiffness number is an integrator quantity. Measured reaction relaxation rates at known equilibrium stocks could test the model linearization.

**Unit** s⁻¹

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

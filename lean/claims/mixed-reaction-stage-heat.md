<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# FR-89 extended reactions use nonnegative stage heat for a negative endpoint share

On the extended path a passive route at a mixed node books its endpoint share only if the sampled signs agree and the share is nonnegative. Otherwise the three stage dissipations give a nonnegative quadrature.

## Assumptions

- Temperature and step duration are nonnegative. Each passive stage uses the local signed flux and its own affinity.
- The claim concerns the mixed-node selection and stage weights. Attribution on a passive-only node follows a separate rule.
- [Ideal kinetics](ideal-mixed-heat.md) uses a separate implementation. Agreement at sampled times leaves open the possibility of a reversal between samples.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.SaturableReaction.stage_heat](../CellsProofs/Chemistry/SaturableReaction.lean#L91)
- [CellsProofs.Chemistry.SaturableReaction.mixed_heat_nonneg](../CellsProofs/Chemistry/SaturableReaction.lean#L98)
- [CellsProofs.Chemistry.SaturableReaction.negative_share_fallback](../CellsProofs/Chemistry/SaturableReaction.lean#L105)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Imported Cells local passive dissipation theorem](../CellsProofs/Transport/ATPCycle.lean)

Uses [A saturable passive reaction keeps its Haldane equilibrium and flux direction](saturable-reaction-balance.md)

## Numerical comparison

**Checked.** The D563 heat control reproduced D556 exactly. D552 and D556 reproduced the four-species result below on NumPy and compiled CPU JAX.

In the four-species example the sampled signs agreed. The passive route had endpoint share −1.56789 × 10⁻⁵ pJ and stage heat +2.13334 × 10⁻⁵ pJ. Both CPU backends booked the stage value, and the public operator accepted. The mixed-node energy residual was at most 1.11 × 10⁻¹⁵ pJ.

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

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Signed net from the complete turnovers](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2867) · [Step-scaled spectral bound](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3031) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3324) · [Net rate and equilibrium derivative controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L816) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L1466) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Compiled reversible rate and complete turnovers](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2724) · [Sparse equilibrium bound and stage admission](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2885) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L3110) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/tests/unit/test_species_reactions_halfstep.py#L1466) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr89-saturable-kinetics)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** Isolated passive-route heat during the same interval as external work and the changes in each chemical pool at a driven node.

**Unit** pJ per interval

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A saturable passive reaction keeps its Haldane equilibrium and flux direction

For either denominator, an enabled reaction runs forward when ΔG is negative and stalls exactly at zero affinity. Its forward and reverse turnovers have ratio exp(−ΔG/RT). A common positive multiplier preserves this ratio. Any nonnegative multiplier preserves nonnegative dissipation, including a zero multiplier that shuts off both directions.

## Assumptions

- Use positive reactant and product concentrations, saturation constants, effective catalyst and base route multiplier, and one common concentration standard. The additional gating factors may vanish.
- The permitted positive integer share is 1 through 8. Each positive Hill factor has a basal fraction from zero up to one, exclusive. The denominator products are at least one.
- For the modifier result, evaluate a finite family of nonnegative factors at the same state and multiply both directions by their product. The gross ratio requires every factor to be positive. A closed gate can stop both directions at nonzero affinity.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.SaturableReaction.denominator_pos](../CellsProofs/Chemistry/SaturableReaction.lean#L21)
- [CellsProofs.Chemistry.SaturableReaction.saturation_product](../CellsProofs/Chemistry/SaturableReaction.lean#L27)
- [CellsProofs.Chemistry.SaturableReaction.basal_pos](../CellsProofs/Chemistry/SaturableReaction.lean#L32)
- [CellsProofs.Chemistry.SaturableReaction.haldane](../CellsProofs/Chemistry/SaturableReaction.lean#L36)
- [CellsProofs.Chemistry.SaturableReaction.direction](../CellsProofs/Chemistry/SaturableReaction.lean#L50)
- [CellsProofs.Chemistry.SaturableReaction.stall_quotient](../CellsProofs/Chemistry/SaturableReaction.lean#L56)
- [CellsProofs.Chemistry.SaturableReaction.dissipation](../CellsProofs/Chemistry/SaturableReaction.lean#L61)
- [CellsProofs.Chemistry.SaturableReaction.gross_fluxes](../CellsProofs/Chemistry/SaturableReaction.lean#L68)
- [CellsProofs.Chemistry.SaturableReaction.equilibrium_derivative](../CellsProofs/Chemistry/SaturableReaction.lean#L82)
- [CellsProofs.Chemistry.ReactionModifiers.log_scale](../CellsProofs/Chemistry/ReactionModifiers.lean#L15)
- [CellsProofs.Chemistry.ReactionModifiers.gross_ratio](../CellsProofs/Chemistry/ReactionModifiers.lean#L24)
- [CellsProofs.Chemistry.ReactionModifiers.gated_zero](../CellsProofs/Chemistry/ReactionModifiers.lean#L32)
- [CellsProofs.Chemistry.ReactionModifiers.gated_heat](../CellsProofs/Chemistry/ReactionModifiers.lean#L37)

Direct proof subject `cells.species_reaction.reversible_saturable_detailed_balance@1`, `cells.operator.local_species_reactions@1`

Proof sources [Imported Mathlib derivative of a real exponential](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Imported Cells finite geometric sum for complete turnovers](../CellsProofs/Chemistry/MitochondrialStall.lean) · [Modular rate laws in Liebermeister et al., mathematical context for the locally proved denominators](https://doi.org/10.1093/bioinformatics/btq141) · [Imported Mathlib Real.log_prod for positive modifiers](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L369) · [Imported Mathlib Finset.prod_eq_zero_iff for closed gates](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/GroupWithZero/Finset.lean#L46) · [Imported Cells gross_fluxes specialized to a common rate factor](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/lean/CellsProofs/Chemistry/SaturableReaction.lean#L68)

Uses [Passive equilibrium constants multiply to one around a closed reaction cycle](passive-reaction-cycles.md)

## Numerical comparison

**Checked.** The D563 rate and modifier outputs matched D556 byte for byte. The engine’s expanded cancellation regression also passed. All 576 modifier cases and the baseline rate grid reproduced the D552 output on D556. The separate engine controls passed for all six permutations of cancelling weights, snapshot reload and refusal of nonfinite modifier observations.

On D552 all 576 cases with three simultaneous modifiers passed. Both CPU backends recovered the gross ratio in all 192 enabled cases. Of the 384 disabled cases, 256 had nonzero affinity. Both turnovers still vanished. The earlier rate grid and all six extreme-rate probes also passed.

After D499, all 768 active and 128 disabled observations passed. NumPy and compiled CPU JAX matched the signed and one-way rates at both capacities for B = 3.96, 4.00 and 4.04 mM. At 10³⁰⁸ mM/s the previous +∞, NaN and −∞ became finite forward flux, exact zero and finite reverse flux. The equilibrium derivative test passed for shares 1 through 8.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Two-word accumulation](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5113) · [Constitutive factors](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5396) · [Gross and net rates](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5637) · [Cancellation controls](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_species_reactions.py#L2448) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/tissue/species_reactions_fixtures.py#L50) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_species_reactions_halfstep.py#L60) · [Common-factor identities](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/ReactionModifiers.lean) · [Reaction and evaluation helpers](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/reaction_modifiers.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Rates](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5637) · [Spectral bound](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5957) · [Stage heat](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L6104) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/tissue/species_reactions_fixtures.py#L50) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_species_reactions_halfstep.py#L60) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Modifier evaluation](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5278) · [Binding, motor and precursor factors](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5418) · [Composition and gate closure](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5476) · [Rate prefactor](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5594) · [Gross and signed turnovers](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5657) · [All six modifier types](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L2074) · [Molecularity and cycle controls](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_refusals.py#L3189) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/tissue/species_reactions_fixtures.py#L50) · [Modifier finiteness](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5486) · [Observation](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L7107) · [Reload and key permutations](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions.py#L2448) · [Extreme modifier controls](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions.py#L2662) · [Common-factor identities](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionModifiers.lean) · [Reaction and evaluation helpers](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/reaction_modifiers.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d556-pressure)

[Tested engine 14952fb602e7](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed net from complete turnovers](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5671) · [Step-scaled spectrum](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5833) · [Mixed-node share and stage fallback](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L6196) · [Four-species counterexample](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L1466) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d556-pressure)

[Tested engine 14952fb602e7](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Modifier evaluation](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5259) · [Binding, motor and precursor factors](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5399) · [Composition and gate closure](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5456) · [Rate prefactor](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5560) · [Gross and signed turnovers](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5623) · [All six modifier types](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L2074) · [Molecularity and cycle controls](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_refusals.py#L3189) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/tissue/species_reactions_fixtures.py#L50) · [Common-factor identities](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionModifiers.lean) · [Reaction and evaluation helpers](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/reaction_modifiers.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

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

**Open.** Separately assayed equilibrium quotient compared with the quotient inferred from directional kinetics. A modifier experiment measures speed and the eventual plateau.

- [Rabbit-muscle phosphoglucose isomerase approaches the same equilibrium from either reaction direction at 30 °C.](../WET_LAB_EVIDENCE.md#pair-saturable-pgi-haldane-equilibrium) · Supported by both studies
- [Added phosphate increases two-hour conversion of sodium fumarate in the two tested preparations.](../WET_LAB_EVIDENCE.md#pair-fumarase-phosphate-two-hour-conversion) · Supported by both studies
- [Phosphate increases fumarase conversion while preserving the apparent equilibrium quotient under matched solution conditions.](../WET_LAB_EVIDENCE.md#pair-fumarase-phosphate-rate-and-equilibrium) · Comparison unresolved

Two independent studies measured rabbit-muscle phosphoglucose isomerase equilibrium from both directions. The kinetic Haldane estimates have different residuals. Two other laboratories observed greater two-hour fumarase conversion with added phosphate. One also measured the plateau under both phosphate conditions.

**Unit** dimensionless equilibrium quotient

### kahana1960_pgi_recovery

Rabbit-muscle phosphoglucose isomerase at 30 °C, pH 8. Table I for directional kinetics, Table II B for equilibrium and Fig. 3 for approaches from either side. [Kahana et al. (1960)](https://doi.org/10.1016/S0021-9258(18)64594-6)

- **Evidence role** held out from fitting
- **Fit** Separate forward and reverse initial-rate fits
- **Evaluation** Separately assayed equilibrium concentration ratio at 30 °C
- **Observed** 0.2976190476190476 dimensionless equilibrium quotient
- **Predicted** 0.4035502958579882 dimensionless equilibrium quotient

Kinetic and equilibrium assays used different additives. The tabulated quotient has no propagated uncertainty for this comparison.

The separately measured forward and reverse rate constants imply a larger equilibrium ratio than the direct assay. The plotted Fig. 3 curves use an assumed equilibrium and supply no additional observations. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-saturable-kinetics)

### dyson1968_pgi_equilibrium

Independently purified rabbit-muscle phosphoglucose isomerase at 30 °C, pH 8.5, ionic strength 0.12. Table I for the kinetic and equilibrium estimates, Fig. 13 for the endpoint measurements. [Dyson and Noltmann (1968)](https://doi.org/10.1016/S0021-9258(18)93559-3)

- **Evidence role** held out from fitting
- **Fit** Separate forward and reverse initial-rate fits
- **Evaluation** Separately assayed equilibrium concentration ratio at 30 °C
- **Observed** 0.3 dimensionless equilibrium quotient
- **Predicted** 0.3171804522972595 dimensionless equilibrium quotient

The paper gives uncertainties on the kinetic parameters. Their joint covariance and a matched error interval for the residual are unavailable.

The kinetic Haldane quotient is 0.317, close to the directly measured 0.300. The assay was independent of the fit. This retrospective comparison has no preregistered tolerance. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-saturable-kinetics)

### kitahara1960_phosphate_fumarase

Fumarase preparation at pH 5.8 and 30 °C. Fig. 3 and Table 3, sodium fumarate arms with 0 and 47.6 mM phosphate. [Kitahara, Fukui and Misawa (1960)](https://doi.org/10.2323/jgam.6.108)

- **Evidence role** descriptive

Graph readings have roughly ±3 percentage points of reading precision. Sample counts and endpoint error bars are unavailable.

At two hours about 40% versus 63% of fumarate had reacted. Both plateau malate/fumarate quotients were 4.4 to printed precision. The phosphate arm infers the product from residual fumarate. The rate and endpoint series had different starting substrate loads. This gives one experiment on a modifier and an equilibrium. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-saturable-kinetics)

### clutterbuck1928_muscle_phosphate

Muscle pulp supplied with sodium fumarate, pH 7.2 and 38 °C. Printed table on p. 1197, control and 0.052 M added phosphate. Fig. 1 ends at 90 min. [Clutterbuck (1928)](https://doi.org/10.1042/bj0221193)

- **Evidence role** descriptive

A representative experiment. The table gives no replicate count or error on these paired amounts.

Polarimetry gave 0.34 and 0.78 g malate after 15 min, and 2.02 and 2.94 g after two hours, at 0 and 52 mM added phosphate. Both arms still accumulated product at the last sample. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-fumarase-modifier)

### bock1953_fumarase_ionic_strength

Crystalline pig-heart fumarase, pH 7.3 and 25 °C. NaCl held ionic strength at 0.50 M in the matched endpoint series. Fig. 1 and Eqs. 2–4, phosphate series with and without NaCl adjustment. [Bock and Alberty (1953)](https://doi.org/10.1021/ja01104a043)

- **Evidence role** descriptive

The figure gives no per-point uncertainty or replicate count. Malate was calculated by material balance from UV-assayed terminal fumarate.

The apparent malate/fumarate quotient remained near 4.8 across phosphate levels at fixed ionic strength. It varied where ionic strength changed with phosphate. The fixed-strength endpoint series lacks a matched rate comparison. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-fumarase-modifier)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

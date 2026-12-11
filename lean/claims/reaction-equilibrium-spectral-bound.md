<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A sparse bound on passive reaction relaxation at equilibrium

For each nonzero real equilibrium mode of the passive network, the relaxation rate is nonnegative and bounded by the smaller of the trace and the largest species-row estimate. SSPRK(3,3) preserves neutral modes and contracts positive modes when the scaled rate is at most one and the step is positive.

## Assumptions

- Effective stocks are positive, equilibrium one-way turnovers are nonnegative, and the perturbation satisfies the stoichiometric equilibrium eigen-equations.
- The derivative of the rate prefactor cancels at zero affinity. The finite-step claim is about the equilibrium linearization.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ReactionSpectralBound.trace_energy_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L42)
- [CellsProofs.Chemistry.ReactionSpectralBound.row_energy_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L51)
- [CellsProofs.Chemistry.ReactionSpectralBound.mode_energy](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L72)
- [CellsProofs.Chemistry.ReactionSpectralBound.rho_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L93)
- [CellsProofs.Chemistry.ReactionSpectralBound.ssprk_gain](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L115)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Imported Mathlib finite Cauchy–Schwarz inequality, specialized to the stock and absolute stoichiometric weights](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Ring/Finset.lean#L182)

Uses [A saturable passive reaction keeps its Haldane equilibrium and flux direction](saturable-reaction-balance.md)

## Numerical comparison

**Failed.** Four equilibrium networks exercised both branches of the bound and a zero mode. The five-route Jacobian matched the independent dense form. Separately, at 100 fmol per stock, unit share, capacity 10³⁰⁶ mM/s and half-step 10⁻³⁰⁷ s, both complete turnovers are finite but their sum overflows. The exact hρ is 0.2. The public operator refuses.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Compiled reversible rate and complete turnovers](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2724) · [Sparse equilibrium bound and stage admission](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2885) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L3110) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/tests/unit/test_species_reactions_halfstep.py#L1466) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr89-saturable-kinetics)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** The stiffness number is an integrator quantity. Measured reaction relaxation rates at known equilibrium stocks could test the model linearization.

**Unit** s⁻¹

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

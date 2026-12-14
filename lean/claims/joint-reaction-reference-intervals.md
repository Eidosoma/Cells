<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Compatibility of independent reference intervals for the same reaction

A nonempty finite family of estimates of one reaction free energy admits a common value exactly when every lower endpoint is at or below every upper endpoint.

## Assumptions

- All estimates refer to the same signed stoichiometry, temperature, standard state and units. Each uncertainty band supplies inclusive endpoints. The theorem concerns one scalar reaction energy.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ReactionCycles.common_reference_iff](../CellsProofs/Chemistry/ReactionCycles.lean#L82)

Proof sources [Mathlib maximum of a function on a finite nonempty set, specialized to the lower endpoints](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Max.lean#L507)

Uses [Passive equilibrium constants multiply to one around a closed reaction cycle](passive-reaction-cycles.md)

## Numerical comparison

**Checked.** The landed audit rejects both reference orderings of the inconsistent triplet and the two extremes on their own. Each rejecting coefficient vector closes and exceeds its combined allowance. It accepts a single touching point and a positive-width overlap. The general multireaction solver extends beyond this theorem.

**Engine** `cells.model.resolved_pump_composite@1`

[Joint feasibility over rational coefficients](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/src/cells/registry/thermodynamic_consistency.py#L235) · [Public audit of parsed reaction references](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/src/cells/registry/thermodynamic_consistency.py#L1006) · [Species and reaction fixture](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/validation/tissue/species_reactions_fixtures.py#L50) · [Common interval characterization](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Chemistry/ReactionCycles.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/thermodynamic_reference_intervals.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#passive-cycle-roots)

[Tested engine ab4b3e59a84f](https://github.com/Eidosoma/Cells/commit/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Open.** Independent measurements of the same signed reaction free energy with matched standard conditions and reported uncertainty bands.

The five controls use synthetic reference values. An experimental network-closure comparison has its own evidence record.

**Unit** ΔG°/(RT)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

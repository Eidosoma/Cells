<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Compatibility of independent reference intervals for the same reaction

A nonempty finite family of estimates of one reaction free energy admits a common value exactly when every lower endpoint is at or below every upper endpoint.

## Assumptions

- All estimates refer to the same signed stoichiometry, temperature, standard state and units. Each uncertainty band supplies inclusive endpoints. The theorem concerns one scalar reaction energy.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ReactionCycles.common_reference_iff](../CellsProofs/Chemistry/ReactionCycles.lean#L66)

Proof sources [Mathlib maximum of a function on a finite nonempty set, specialized to the lower endpoints](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Max.lean#L507)

Uses [Passive equilibrium constants multiply to one around a closed reaction cycle](passive-reaction-cycles.md)

## Numerical comparison

**Checked.** The landed audit rejects both reference orderings of the inconsistent triplet and the two extremes on their own. Each rejecting coefficient vector closes and exceeds its combined allowance. It accepts a single touching point and a positive-width overlap. The general multireaction solver extends beyond this theorem.

**Engine** `cells.model.resolved_pump_composite@1`

[Joint feasibility over rational coefficients](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/src/cells/registry/thermodynamic_consistency.py#L239) · [Public audit of parsed reaction references](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/src/cells/registry/thermodynamic_consistency.py#L1002) · [Species and reaction fixture](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/validation/tissue/species_reactions_fixtures.py#L50) · [Common interval characterization](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/CellsProofs/Chemistry/ReactionCycles.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/checks/thermodynamic_reference_intervals.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/PROGRESS.md#landed-reference-intervals)

[Tested engine de9bfe8a617f](https://github.com/Eidosoma/Cells/commit/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c) · [Evidence checkpoint 2272788cefaa](https://github.com/Eidosoma/Cells/commit/2272788cefaa8e57b9ebcc0acf861fe1e19724e0)

## Biological evidence

**Open.** Independent measurements of the same signed reaction free energy with matched standard conditions and reported uncertainty bands.

The five controls use synthetic reference values. An experimental network-closure comparison has its own evidence record.

**Unit** ΔG°/(RT)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Electroneutral symport reverses when endpoint concentration products are equal

For the two-ion and the Na/K/two-anion cycle laws, positive available capacity gives net import exactly when the source concentration product exceeds the destination product. The absolute rate is bounded by the available capacity and the cycle dissipates nonnegative heat.

## Assumptions

- Concentrations are positive and use the same units at both endpoints. Each ion’s exponent is its count per cycle. Net positive flux goes from P to N. The cycle’s standard free-energy difference and transported charge are zero.
- The two-ion population declares one or two cations and one or two anions in an electroneutral ratio. The other law moves one Na, one K and two monovalent anions. Neither form includes a fuel or mechanical load.
- Capacity times availability is nonnegative. An inactive population has zero flux at any gradient. The stall equivalence requires positive available capacity. The engine admits dimensionless free energy log(N/P) ≤ 80.

## Lean proof

**Proved**

- [CellsProofs.Transport.ReversibleSymport.rate_eq_tanh](../CellsProofs/Transport/ReversibleSymport.lean#L30)
- [CellsProofs.Transport.ReversibleSymport.stall_iff](../CellsProofs/Transport/ReversibleSymport.lean#L37)
- [CellsProofs.Transport.ReversibleSymport.import_iff](../CellsProofs/Transport/ReversibleSymport.lean#L41)
- [CellsProofs.Transport.ReversibleSymport.capacity_bound](../CellsProofs/Transport/ReversibleSymport.lean#L45)
- [CellsProofs.Transport.ReversibleSymport.heat_nonneg](../CellsProofs/Transport/ReversibleSymport.lean#L55)
- [CellsProofs.Transport.ReversibleSymport.salt_affinity](../CellsProofs/Transport/ReversibleSymport.lean#L66)
- [CellsProofs.Transport.ReversibleSymport.nkcc_affinity](../CellsProofs/Transport/ReversibleSymport.lean#L74)

Direct proof subject `cells.cycle.electroneutral_symport_reversible_tanh@1`, `cells.cycle.na_k_2anion_symport_reversible_tanh@1`

Proof sources [Mathlib’s real hyperbolic tangent identity, specialized to the cycle affinity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L717) · [Mathlib’s log quotient, used locally to derive both concentration products](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

## Numerical comparison

**Checked.** All 192 compiled CPU rate checks passed against a 60-digit concentration-product reference. The maximum absolute error was 1.78 × 10⁻¹⁵ fmol/s at unit capacity. Charge transport was zero and heat nonnegative. Giving a synthetic cycle one anion instead of two reversed its predicted direction.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.electroneutral_symport_reversible_tanh@1`, `cells.cycle.na_k_2anion_symport_reversible_tanh@1`

[Two-ion counts and carrier form](https://github.com/Eidosoma/Cells/blob/f2d45914c033d290fb61384aa0929add1c886c34/src/cells/laws/cycles/electroneutral_symport_reversible_tanh.py#L51) · [Sodium, potassium and two anions per cycle](https://github.com/Eidosoma/Cells/blob/f2d45914c033d290fb61384aa0929add1c886c34/src/cells/laws/cycles/na_k_2anion_symport_reversible_tanh.py#L48) · [Monomial evaluation and signed flux](https://github.com/Eidosoma/Cells/blob/f2d45914c033d290fb61384aa0929add1c886c34/src/cells/laws/cycles/forms.py#L1563) · [Tissue cycle readout and heat](https://github.com/Eidosoma/Cells/blob/f2d45914c033d290fb61384aa0929add1c886c34/src/cells/kinds/transporter.py#L3387) · [Independent concentration-product reference and stage fixture](https://github.com/Eidosoma/Cells/blob/f2d45914c033d290fb61384aa0929add1c886c34/tests/unit/test_cycle_kind.py#L2025) · [Lean proof](https://github.com/Eidosoma/Cells/blob/50affd580d46e7432ec8fd3aaa411c3dacbe5876/lean/CellsProofs/Transport/ReversibleSymport.lean) · [Initial concentrations and graph-read net sodium](https://github.com/Eidosoma/Cells/blob/50affd580d46e7432ec8fd3aaa411c3dacbe5876/lean/checks/data/haas1982_symport_reversal.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/50affd580d46e7432ec8fd3aaa411c3dacbe5876/lean/checks/reversible_symport.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/50affd580d46e7432ec8fd3aaa411c3dacbe5876/lean/PROGRESS.md#reversible-symport)

[Tested engine f2d45914c033](https://github.com/Eidosoma/Cells/commit/f2d45914c033d290fb61384aa0929add1c886c34) · [Evidence checkpoint 50affd580d46](https://github.com/Eidosoma/Cells/commit/50affd580d46e7432ec8fd3aaa411c3dacbe5876)

## Biological evidence

**Open.** Net inward cation transport as external chloride crosses the concentration-product reversal, with intracellular ion activities measured over the same interval.

Duck erythrocytes switched from net sodium loss to gain between 50 and 100 mM external chloride. The initial 1:1:2 product predicts 64.47 mM. The flux scale, precise crossing and independent replication remain open. [Haas et al., Fig. 7](https://doi.org/10.1085/jgp.80.1.125)

**Unit** mM chloride and mmol Na per kg cell solids per 10 min

### haas1982_duck_net_sodium@1

Duck red cells at 41 °C, 30 mM external Na and 100 mM external K. Initial cell Na, K and Cl were 7.8, 174.9 and 95.6 mM. Figure 7, printed page 142. Net sodium change with norepinephrine minus the parallel curve with furosemide present. [Haas, Schmidt and McManus (1982), Fig. 7](https://doi.org/10.1085/jgp.80.1.125)

- **Evidence role** descriptive

Graph-read flux differences have no pointwise errors. The two markers nearly overlap at 50 mM. The drawn curves cross near 52 mM without a sampled point there.

At 25, 50, 100 and 150 mM bath chloride the graph-read differences are approximately −5.8, −0.4, +6.8 and +11.5 mmol/kg cell solids over ten minutes. The predicted initial signs match. Interval flux magnitude needs a preparation-specific capacity and time-matched conditions. [Dataset manifest](../checks/data/haas1982_symport_reversal.json) · [Comparison verdict](../PROGRESS.md#reversible-symport)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

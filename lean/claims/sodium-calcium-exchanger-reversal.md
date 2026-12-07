<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Three sodium ions and one calcium ion set the exchanger reversal voltage

An active cycle exports calcium exactly when V_N − V_P is below 3 E_Na − 2 E_Ca. The common saturation and capacity factors cancel at reversal. Raising internal sodium by a factor f shifts that voltage by −3 (RT/F) ln(f) at fixed calcium and external sodium.

## Assumptions

- A forward cycle imports three Na⁺ from P to N and exports one Ca²⁺ from N to P. It moves one positive charge inward. Voltage and Nernst potentials use N minus P and the same units.
- Free concentrations are positive at the exchanger, the standard chemical terms cancel, and RT/F is positive. The two one-way rates share a positive capacity, availability and saturation denominator. The native monomial form admits ΔG/(RT) ≤ 80.
- The half-voltage split and the saturation parameters are the engine’s synthetic kinetics. The biological comparison uses a current zero with nominal bulk or pipette concentrations.

## Lean proof

**Proved**

- [CellsProofs.Transport.SodiumCalciumExchange.symmetric_barrier_rate](../CellsProofs/Transport/SodiumCalciumExchange.lean#L26)
- [CellsProofs.Transport.SodiumCalciumExchange.drive_relative_to_reversal](../CellsProofs/Transport/SodiumCalciumExchange.lean#L36)
- [CellsProofs.Transport.SodiumCalciumExchange.active_stall_iff](../CellsProofs/Transport/SodiumCalciumExchange.lean#L43)
- [CellsProofs.Transport.SodiumCalciumExchange.calcium_export_iff](../CellsProofs/Transport/SodiumCalciumExchange.lean#L50)
- [CellsProofs.Transport.SodiumCalciumExchange.internal_sodium_shift](../CellsProofs/Transport/SodiumCalciumExchange.lean#L58)
- [CellsProofs.Transport.SodiumCalciumExchange.inward_charge](../CellsProofs/Transport/SodiumCalciumExchange.lean#L67)

Direct proof subject `cells.cycle.sodium_calcium_exchange_symmetric_barrier@1`

Proof sources [Cells specializes its local cycle flux, sign and stall theorems](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/lean/CellsProofs/Transport/ATPCycle.lean#L23) · [Mathlib log of a quotient, used for the sodium and calcium Nernst terms](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md)

## Numerical comparison

**Checked.** Three combinations of capacity and half-saturations gave 15 compiled outward-current roots across five ionic conditions. Their maximum absolute departure from the 3:1 formula was below 5 × 10⁻¹⁴ mV. A 60-digit calculation checked the net and both one-way rates. The four ion rows, charge sign, heat sign, half-voltage split and alternative 4:1 root control all passed.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.sodium_calcium_exchange_symmetric_barrier@1`

[Three-sodium, one-calcium cycle and barrier parameters](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/src/cells/laws/cycles/sodium_calcium_exchange_symmetric_barrier.py#L61) · [Monomial one-way rate and signed flux](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/src/cells/laws/cycles/forms.py#L1563) · [Cycle free energy and endpoint orientation](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/src/cells/kinds/transporter.py#L2439) · [Outward current, heat and ion rows](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/src/cells/kinds/transporter.py#L3387) · [Independent decimal one-way rates and voltage-clamp fixture](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/tests/unit/test_cycle_kind.py#L1991) · [Lean proof](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/lean/CellsProofs/Transport/SodiumCalciumExchange.lean) · [Ventricular current reversal measurements](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/lean/checks/data/ncx_current_reversals.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/lean/checks/sodium_calcium_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/a13a0fe6fd4731167cf339016eb9c3ae259674e3/lean/PROGRESS.md#sodium-calcium-exchange)

[Tested engine a13a0fe6fd47](https://github.com/Eidosoma/Cells/commit/a13a0fe6fd4731167cf339016eb9c3ae259674e3) · [Evidence checkpoint a13a0fe6fd47](https://github.com/Eidosoma/Cells/commit/a13a0fe6fd4731167cf339016eb9c3ae259674e3)

## Biological evidence

**Mixed.** Zero of the exchanger-specific membrane current at known membrane-face sodium and calcium activities.

- [A fixed three-sodium, one-calcium exchange cycle predicts ventricular exchanger current reversal from the supplied bulk ion concentrations.](../WET_LAB_EVIDENCE.md#pair-ncx-ventricular-current-reversal) · Different experimental results

The early whole-cell current reversed near the 3:1 prediction. In excised patches, all four example reversals were more positive than the 3:1 prediction from bulk concentrations. Matched local activities remain open. [Hinata et al., Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290698/#tbl3) · [Fujioka et al., Figs. 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2269815/)

**Unit** mV (inside minus outside)

### hinata2002_ncx_initial_current@1

Guinea-pig ventricular whole cells, 36 °C. Bath Na and Ca were 200 and 0.5 mM. Pipette Na was 20 mM and free Ca was set to 226 nM. Figure 5 and Table 3, initial exchanger current during nickel washout. [Hinata et al. (2002)](https://doi.org/10.1113/jphysiol.2002.025866)

- **Evidence role** descriptive

Means ± SEM. Table 3 gives n = 5 and 7 at the two holds, while Results gives n = 5 for both. Figure 3 measured intracellular calcium in a different condition.

Against −21.15 mV from the prescribed concentrations, early reversal was −22 ± 2 mV at a −20 mV hold and −19 ± 4 mV at a −90 mV hold. Both residuals are smaller than one reported SEM. [Dataset manifest](../checks/data/ncx_current_reversals.json) · [Comparison verdict](../PROGRESS.md#sodium-calcium-exchange)

### fujioka2000_ncx_patch_current@1

Excised inside-out guinea-pig ventricular macro patches at 36–37 °C. The pipette had 145 mM Na and 2 mM Ca. Cytoplasmic solution free Ca was set to 1 µM. Figure 2B and accompanying Results, four fitted zero-current voltages. Figure 3B gives apparent coupling across patches. [Fujioka, Komeda and Matsuoka (2000)](https://doi.org/10.1111/j.1469-7793.2000.t01-2-00339.x)

- **Evidence role** descriptive

The illustrative I–V zeros have no pointwise uncertainty. The separate coupling estimate at 25 mM cytoplasmic Na is 4.1 ± 0.3 SD over seven patches, using bulk concentrations in place of local activities.

At 9, 15, 25 and 40 mM cytoplasmic Na, observed fitted current zeros were +42.5, +15.0, +5.0 and −29.5 mV. Cells gives +19.68, −21.21, −62.10 and −99.73 mV at 36.5 °C. The measured shifts establish a preparation-specific discrepancy under the supplied concentrations. [Dataset manifest](../checks/data/ncx_current_reversals.json) · [Comparison verdict](../PROGRESS.md#sodium-calcium-exchange)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

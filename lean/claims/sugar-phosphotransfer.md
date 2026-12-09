<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Chemical stall and material balance of PEP-dependent sugar transport

One forward extent consumes external sugar and internal PEP and produces equal amounts of internal sugar phosphate and pyruvate. Each side has zero charge change. At a fixed product load, the forward/reverse ratio is the external sugar activity divided by its chemical stall activity.

## Assumptions

- The crossing sugar is neutral. Internal PEP, sugar phosphate and pyruvate have charge −3, −2 and −1 in the declared base forms.
- Activities are positive, share a concentration standard, and the population has a positive enabled forward prefactor. Free values and standard potentials are fixed across a voltage comparison.
- The saturation constants are positive. The law represents the net phosphotransfer cycle in a single step.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.SugarPhosphotransfer.material_balance](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L18)
- [CellsProofs.Chemistry.SugarPhosphotransfer.side_charges](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L22)
- [CellsProofs.Chemistry.SugarPhosphotransfer.sugar_per_pep](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L27)
- [CellsProofs.Chemistry.SugarPhosphotransfer.energy_at_load](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L36)
- [CellsProofs.Chemistry.SugarPhosphotransfer.voltage_independent](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L45)
- [CellsProofs.Chemistry.SugarPhosphotransfer.detailed_balance](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L49)
- [CellsProofs.Chemistry.SugarPhosphotransfer.load_direction](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L58)
- [CellsProofs.Chemistry.SugarPhosphotransfer.load_shift](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L76)
- [CellsProofs.Chemistry.SugarPhosphotransfer.bounded_saturation](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L81)
- [CellsProofs.Chemistry.SugarPhosphotransfer.heat_nonneg](../CellsProofs/Chemistry/SugarPhosphotransfer.lean#L85)

Direct proof subject `cells.cycle.pep_sugar_phosphotransferase@1`

Proof sources [Mathlib Real.log_mul and Real.log_div, imported for the chemical stall specialization](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125-L132) · [Cells reversible-flux sign and heat proofs imported here](../CellsProofs/Transport/ATPCycle.lean) · [Cells saturation and one-way ratio proofs reused for this cycle](../CellsProofs/Chemistry/RespiratoryQuinone.lean)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md) · [Nonpumping NADH oxidation stalls on chemical balance at every voltage](nonpumping-nadh-quinone.md)

## Numerical comparison

**Checked.** The compiled transporter reproduced 36 forward, stalled and reverse states, each material row, the one-way ratio, charge and heat. All 12 external-sugar zeros matched the four synthetic roots of 0.5, 0.125, 1 and 2 mM within 10⁻¹² mM. Across −120, 0 and +60 mV the readouts were bitwise invariant for each chemical clamp.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.pep_sugar_phosphotransferase@1`

[Four cycle roles, valences and saturating prefactor](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/laws/cycles/pep_sugar_phosphotransferase.py) · [Native transporter material rows, charge and heat](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/kinds/transporter.py#L4548) · [Finite tissue fixture](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/tests/unit/test_cycle_kind.py#L5267) · [Chemical stall and stoichiometric proof](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/CellsProofs/Chemistry/SugarPhosphotransfer.lean) · [Fuel and sugar observations](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/data/sugar_phosphotransfer.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/sugar_phosphotransfer.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/PROGRESS.md#fr82-sugar-phosphotransfer)

[Tested engine 8bf7217a4b87](https://github.com/Eidosoma/Cells/commit/8bf7217a4b8740a871254177c89c5d2042b50342) · [Evidence checkpoint f0b7267b386d](https://github.com/Eidosoma/Cells/commit/f0b7267b386d2f952adc7636d236f838960065f1)

## Biological evidence

**Supported.** Uptake of a neutral sugar analogue accompanied by PEP depletion or transfer of donor phosphate into sugar phosphate.

- [Forward accumulation of a neutral sugar analogue is coupled to transfer of PEP phosphate into sugar phosphate.](../WET_LAB_EVIDENCE.md#pair-pts-forward-phosphate-transfer) · Supported by both studies

Two independent studies support forward coupling. One gives a directly comparable early uptake/depletion ratio of 0.925 against 1.00 in Cells. A second absolute ratio, four simultaneous material rows and a measured chemical reversal remain open.

**Unit** mol sugar accumulated per mol PEP depleted in the whole-cell assay; fractional label recovery in the vesicle assay

### thompson1977_coupled_sugar

Dairy streptococcal cells accumulated a neutral sugar analogue while depleting PEP. The reported first-minute rates were 9.9 and 10.7 µmol per g dry cells per min. Fig. 4, initial tangents; Fig. 2, product identification [Thompson and Thomas (1977)](https://doi.org/10.1128/jb.130.2.583-595.1977)

- **Evidence role** descriptive
- **Observed** 0.9252336448598132 mol sugar accumulated per mol PEP depleted in the whole-cell assay; fractional label recovery in the vesicle assay
- **Predicted** 1 mol sugar accumulated per mol PEP depleted in the whole-cell assay; fractional label recovery in the vesicle assay

The ratio uses graph tangents. A sampling error and replicate count for it are unavailable.

The forward ratio lies about 7.5% below the ideal material ratio. No paired pyruvate series was reported. [Dataset manifest](../checks/data/sugar_phosphotransfer.json) · [Comparison verdict](../PROGRESS.md#fr82-sugar-phosphotransfer)

### kaback1968_pep_phosphate_recovery

E. coli membrane vesicles transferred labelled donor phosphate into methylglucoside phosphate. Donor plus product label approached the initial donor label in the suspension. Fig. 7A–B and Table III [Kaback (1968)](https://doi.org/10.1016/S0021-9258(19)34196-1)

- **Evidence role** descriptive

A numeric error for the recovery ratio is unavailable. Labelled phosphoglycerate co-migrated in the donor spot.

The isotope balance supports forward phosphate transfer. Localization was checked separately. The assay leaves the absolute uptake/depletion ratio and pyruvate balance open. [Dataset manifest](../checks/data/sugar_phosphotransfer.json) · [Comparison verdict](../PROGRESS.md#fr82-sugar-phosphotransfer)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

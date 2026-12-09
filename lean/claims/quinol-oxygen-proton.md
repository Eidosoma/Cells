<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Oxygen load shifts quinol-oxidase stall according to outward proton count

One oxidase turnover reduces one O₂ with four electrons and moves the declared number of proton equivalents outward. With a positive proton count h, multiplying O₂ activity by f shifts the N-minus-P stall voltage by −RT ln(f)/(F h). A zero proton count gives a chemical stall that is independent of voltage.

## Assumptions

- Positive free activities at fixed temperature with a common standard frame. The oxygen shift holds the quinone ratio, standard potentials and free proton activities on both sides fixed.
- The active law has positive available capacity and saturation constants and four affinity shares. One turnover oxidizes two quinols. The integer proton count is between 0 and 12 per O₂.
- The P-side material row represents total outward proton equivalents in the effective cycle. An oxygen-pulse pH assay also detects protons released by quinol oxidation.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.RespiratoryQuinone.saturation_bounds](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L18)
- [CellsProofs.Chemistry.RespiratoryQuinone.oxidase_rate_four](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L57)
- [CellsProofs.Chemistry.RespiratoryQuinone.oxidase_direction](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L61)
- [CellsProofs.Chemistry.RespiratoryQuinone.oxidase_neutral](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L66)
- [CellsProofs.Chemistry.RespiratoryQuinone.oxidase_stall](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L70)
- [CellsProofs.Chemistry.RespiratoryQuinone.oxygen_stall_shift](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L79)
- [CellsProofs.Chemistry.RespiratoryQuinone.protons_per_electron](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L88)
- [CellsProofs.Chemistry.RespiratoryQuinone.one_way_ratio](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L93)
- [CellsProofs.Chemistry.RespiratoryQuinone.oxidase_heat_nonneg](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L103)

Direct proof subject `cells.cycle.quinol_oxygen_proton_cycle@1`

Proof sources [Mathlib geometric-sum identity imported through the Cells affinity-share proof](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GeomSum.lean#L239) · [Mathlib Real.log_mul imported to express a multiplicative oxygen change](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Cells shared-affinity flux specialization](../CellsProofs/Chemistry/MitochondrialStall.lean)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md) · [Mitochondrial cycles reverse at zero free energy and dissipate power in either direction](mitochondrial-stall-heat.md)

## Numerical comparison

**Checked.** Compiled currents, rates, heat and complete material rows matched the reference at all 13 permitted proton counts. The 24 native O₂-row voltage roots for counts 1–12 agreed within 10⁻⁸ mV. At h = 8 a fourfold oxygen increase moved stall −4.63138 mV. At h = 0 the O₂ root was 0.125 mM at all three clamps. The compiled P-side row divided by four times the consumed O₂ gave 0, 1 and 2 H⁺/e⁻ at h = 0, 4 and 8.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.quinol_oxygen_proton_cycle@1`

[Four-electron oxygen reduction, translocated charge and affinity sharing](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/laws/cycles/quinol_oxygen_proton_cycle.py) · [Transporter flux, material rows, current and heat](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/kinds/transporter.py#L4548) · [Respiratory world and separate engine controls](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/tests/unit/test_cycle_kind.py#L5267) · [Lean proofs](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/CellsProofs/Chemistry/RespiratoryQuinone.lean) · [Source measurements and assay scope](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/checks/data/respiratory_quinone.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/checks/respiratory_quinone.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/PROGRESS.md#fr82-respiratory-quinone)

[Tested engine 8bf7217a4b87](https://github.com/Eidosoma/Cells/commit/8bf7217a4b8740a871254177c89c5d2042b50342) · [Evidence checkpoint 2f4bc9364b9c](https://github.com/Eidosoma/Cells/commit/2f4bc9364b9cefe98313ca4cfccb7862fea17384)

## Biological evidence

**Supported.** External proton equivalents released per four electron equivalents of delivered oxygen, for wild-type E. coli bo₃.

- [Wild-type E. coli bo₃ releases more outward proton equivalents per electron than the single proton released by quinol chemistry alone.](../WET_LAB_EVIDENCE.md#pair-bo3-excess-outward-protons) · Supported by both studies
- [Effective bulk proton ejection in these proteoliposomes reaches exactly eight outward equivalents per O₂.](../WET_LAB_EVIDENCE.md#pair-bo3-eight-proton-magnitude) · Comparison unresolved

Both labs support ejection above the one scalar H⁺ per electron from quinol chemistry. Their central estimates correspond to 6.88–7.32 H⁺/O₂. The exact ideal eight-equivalent cycle, its oxygen-stall shift and the kinetic prefactor remain quantitatively open.

**Unit** outward H⁺/e⁻ or H⁺/O₂

### verkhovskaya1997_ecbo3_oxygen_pulse@1

An oxygen pulse supplied 2.58 nmol O₂. External acidification gave 1.75 outward H⁺/e⁻, or 7.00 H⁺/O₂. Fig. 1 and Table 1, wild-type proteoliposomes [Verkhovskaya et al. (1997)](https://doi.org/10.1073/pnas.94.19.10128)

- **Evidence role** descriptive

±0.08 SD, 11 experiments. The electron denominator uses four equivalents per supplied O₂.

The central value exceeds the scalar contribution by 0.75 H⁺/e⁻ and falls 0.25 H⁺/e⁻ below the ideal eight-equivalent population. [Dataset manifest](../checks/data/respiratory_quinone.json) · [Comparison verdict](../PROGRESS.md#fr82-respiratory-quinone)

### graf2019_ecbo3_oxygen_pulse@1

An independent E. coli bo₃ preparation gave 1.72 outward H⁺/e⁻ in KCl and 1.83 in the sodium-containing medium. The uncoupler control gave 0.002. Table 1 ecbo₃ rows, Fig. 4 potentiometric method [Graf, Brzezinski and von Ballmoos (2019)](https://doi.org/10.1038/s41598-019-40723-2)

- **Evidence role** descriptive

±0.24 and ±0.04 respectively, two independent reconstitutions per medium. The uncoupler control was ±0.0005, n = 4. Table 1 leaves the spread statistic unspecified.

Both energized conditions exceed the scalar contribution. Their central values fall 0.28 and 0.17 H⁺/e⁻ below the ideal eight-equivalent population. [Dataset manifest](../checks/data/respiratory_quinone.json) · [Comparison verdict](../PROGRESS.md#fr82-respiratory-quinone)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

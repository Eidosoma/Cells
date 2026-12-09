<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Nonpumping NADH oxidation stalls on chemical balance at every voltage

Type-II NADH oxidation consumes one scalar proton on N, makes one quinol, and moves zero net charge across the membrane. At positive available capacity its reversible rate has the sign opposite to the chemical free-energy change and vanishes at chemical balance for every voltage.

## Assumptions

- Free N-side activities are positive and share the declared chemical-potential reference. The N-side valences of NADH, NAD and the scalar proton are −2, −1 and +1.
- Positive capacity, availability and substrate constants make the kinetic prefactor positive. Direct voltage independence holds with concentrations and availability fixed.
- The law models the nonpumping enzyme alone. Downstream quinol oxidation and coupled native pumps have their own charge and energy budgets.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.RespiratoryQuinone.saturation_bounds](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L18)
- [CellsProofs.Chemistry.RespiratoryQuinone.ndh_charge_per_turn](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L30)
- [CellsProofs.Chemistry.RespiratoryQuinone.ndh_voltage_independent](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L33)
- [CellsProofs.Chemistry.RespiratoryQuinone.ndh_stall](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L37)
- [CellsProofs.Chemistry.RespiratoryQuinone.ndh_direction](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L43)
- [CellsProofs.Chemistry.RespiratoryQuinone.one_way_ratio](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L93)
- [CellsProofs.Chemistry.RespiratoryQuinone.ndh_heat_nonneg](../CellsProofs/Chemistry/RespiratoryQuinone.lean#L99)

Direct proof subject `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`

Proof sources [Mathlib pow_le_one₀ imported for the saturation bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L377) · [Cells locally specializes its reversible-cycle sign and heat proofs](../CellsProofs/Transport/ATPCycle.lean)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md) · [Mitochondrial cycles reverse at zero free energy and dissipate power in either direction](mitochondrial-stall-heat.md)

## Numerical comparison

**Checked.** At 310.15 K the compiled NDH extent, all five material rows, one-way ratio and heat matched the analytical reference across three NAD concentrations, three oxygen concentrations and three voltages. Transmembrane charge was zero throughout. With synthetic standard potentials, the NAD root was 1 mM at −60, 0 and +60 mV.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`

[Nonpumping reaction, neutral charge and saturation factors](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/laws/cycles/nadh_quinone_oxidoreductase_nonpumping.py) · [Transporter flux, material rows, current and heat](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/kinds/transporter.py#L4548) · [Respiratory world and separate engine controls](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/tests/unit/test_cycle_kind.py#L5267) · [Lean proofs](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/CellsProofs/Chemistry/RespiratoryQuinone.lean) · [Source measurements and assay scope](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/checks/data/respiratory_quinone.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/checks/respiratory_quinone.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2f4bc9364b9cefe98313ca4cfccb7862fea17384/lean/PROGRESS.md#fr82-respiratory-quinone)

[Tested engine 8bf7217a4b87](https://github.com/Eidosoma/Cells/commit/8bf7217a4b8740a871254177c89c5d2042b50342) · [Evidence checkpoint 2f4bc9364b9c](https://github.com/Eidosoma/Cells/commit/2f4bc9364b9cefe98313ca4cfccb7862fea17384)

## Biological evidence

**Open.** Turnover through NDH-2 and transmembrane protons or charge per NADH oxidized in the same defined preparation.

- [Type-II NADH oxidation alone has zero transmembrane proton cost per turnover.](../WET_LAB_EVIDENCE.md#pair-ndh2-turnover-without-gradient) · Comparison unresolved

The evidence supports quinone reduction without a sustained native gradient attributable to NDH-2. Quantitative bounds on isolated H⁺/NADH, reverse turnover and the adopted saturation formula remain open.

**Unit** H⁺ per NADH for coupling and µmol NADH/min/mg for specific activity

### matsushita1987_ndh_gradient@1

NDH-II-enriched bacterial membranes showed about 100-fold higher NADH:Q1 activity and about 20-fold lower deamino-NADH:Q1 activity than the comparator. Abstract, substrate substitution and inside-out membrane vesicles [Matsushita, Ohnishi and Kaback (1987)](https://doi.org/10.1021/bi00398a029)

- **Evidence role** descriptive

Fold changes are approximate. The public abstract gives no quantitative proton-per-turnover detection limit.

The substrate and gradient controls distinguish the two dehydrogenase activities. Individual proton-flux and turnover measurements at the same isolated NDH-II step remain open. [Dataset manifest](../checks/data/respiratory_quinone.json) · [Comparison verdict](../PROGRESS.md#fr82-respiratory-quinone)

### elguindy2015_ndi1_quinone@1

Reconstituted yeast Ndi1 gave NADH:Q1 specific activity of 23.4 µmol/min/mg. Fig. 4A control with yeast Ndi1, and Fig. 7 for the coupled respiratory chain [Elguindy and Nakamaru-Ogiso (2015)](https://doi.org/10.1074/jbc.M115.641498)

- **Evidence role** descriptive

Three measurements. The absolute Fig. 4A baseline has no stated spread.

Quinone reduction is measured directly. The separate proton-gradient experiments include downstream enzymes. [Dataset manifest](../checks/data/respiratory_quinone.json) · [Comparison verdict](../PROGRESS.md#fr82-respiratory-quinone)

### martinez_reyes2016_ndi1_aox@1

Parallel oxygen-consumption and membrane-potential measurements in a respiratory-deficient human cell line expressing yeast Ndi1 and an alternative oxidase. Fig. 3E,G, day 9 [Martínez-Reyes et al. (2016)](https://doi.org/10.1016/j.molcel.2015.12.002)

- **Evidence role** descriptive

Mean and SEM, n = 3 in the two panels. The potential-sensitive signal is relative.

The bypass restored oxygen consumption while membrane potential remained low. Its signal integrates the two-enzyme pathway and the rest of the cell. [Dataset manifest](../checks/data/respiratory_quinone.json) · [Comparison verdict](../PROGRESS.md#fr82-respiratory-quinone)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

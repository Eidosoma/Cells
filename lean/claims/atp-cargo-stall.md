<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Cargo valence sets the voltage dependence of ATP-driven transport

An active charged transporter stalls at ψ = (ln(c_P/c_N) + g/n)/z and transports cargo from N to P when z(ψ − ψ_stall) is positive. A neutral cargo stalls when g + n ln(c_P/c_N) = 0, independently of voltage.

## Assumptions

- One forward cycle consumes one maintained ATP at N and transports n cargo from N to P. The engine admits n = 1 through 4. The charge in elementary-charge units per cycle is n z.
- Free cargo and fuel activities, absolute temperature, available capacity and the common saturation factor are positive. g is the fuel hydrolysis free energy divided by RT and ψ = F(V_N − V_P)/(RT). The engine’s factored form admits |ΔG/RT| ≤ 80.
- The proton-pump comparison uses the reported hydrolysis-energy estimate and pH coefficient. A separate flux assay supplies the coupling. The synthetic rates are used only to locate the current zero.

## Lean proof

**Proved**

- [CellsProofs.Transport.ATPCargo.drive_from_concentrations](../CellsProofs/Transport/ATPCargo.lean#L18)
- [CellsProofs.Transport.ATPCargo.drive_relative_to_stall](../CellsProofs/Transport/ATPCargo.lean#L25)
- [CellsProofs.Transport.ATPCargo.charged_stall_iff](../CellsProofs/Transport/ATPCargo.lean#L32)
- [CellsProofs.Transport.ATPCargo.charged_forward_iff](../CellsProofs/Transport/ATPCargo.lean#L40)
- [CellsProofs.Transport.ATPCargo.fuel_shift](../CellsProofs/Transport/ATPCargo.lean#L46)
- [CellsProofs.Transport.ATPCargo.neutral_stall_iff](../CellsProofs/Transport/ATPCargo.lean#L51)

Direct proof subject `cells.cycle.atp_driven_transporter_mass_action_positive@2`

Proof sources [Cells specializes the existing active cycle direction, stall and neutral-voltage theorems](https://github.com/Eidosoma/Cells/blob/c7765550a0cbc0c60c930ea65ae5be353a00c2ea/lean/CellsProofs/Transport/ATPCycle.lean#L31) · [Cells imports Mathlib’s log of a quotient for the free concentration ratio](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md)

## Numerical comparison

**Checked.** The 32 charged current roots agreed with the formula within 1.21 × 10⁻¹² mV and the 16 shifts after doubling ADP within 1.54 × 10⁻¹² mV. Eight neutral controls verified voltage independence and chemical stall. Across 120 rate comparisons the largest discrepancy was 4.31 × 10⁻¹⁵ of the one-way sum.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.atp_driven_transporter_mass_action_positive@2`

[Transported cargo, held fuel and stoichiometric range](https://github.com/Eidosoma/Cells/blob/c7765550a0cbc0c60c930ea65ae5be353a00c2ea/src/cells/laws/pumps/atp_transporter_v2.py#L52) · [Cycle free energy and held drive](https://github.com/Eidosoma/Cells/blob/c7765550a0cbc0c60c930ea65ae5be353a00c2ea/src/cells/kinds/transporter.py#L2729) · [Stage current and heat](https://github.com/Eidosoma/Cells/blob/c7765550a0cbc0c60c930ea65ae5be353a00c2ea/src/cells/kinds/transporter.py#L4104) · [Independent 60-digit one-way rates](https://github.com/Eidosoma/Cells/blob/c7765550a0cbc0c60c930ea65ae5be353a00c2ea/tests/unit/test_cycle_kind.py#L2007) · [Neutral transport parity with version 1](https://github.com/Eidosoma/Cells/blob/c7765550a0cbc0c60c930ea65ae5be353a00c2ea/tests/unit/test_cycle_kind.py#L2792) · [Lean proof](https://github.com/Eidosoma/Cells/blob/2f3b956043d6da2b2737402bc8f725a5b3d413a7/lean/CellsProofs/Transport/ATPCargo.lean) · [Published stall inputs and coupling provenance](https://github.com/Eidosoma/Cells/blob/2f3b956043d6da2b2737402bc8f725a5b3d413a7/lean/checks/data/briskin1995_pump_stall.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2f3b956043d6da2b2737402bc8f725a5b3d413a7/lean/checks/atp_cargo.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2f3b956043d6da2b2737402bc8f725a5b3d413a7/lean/PROGRESS.md#atp-cargo-stall)

[Tested engine c7765550a0cb](https://github.com/Eidosoma/Cells/commit/c7765550a0cbc0c60c930ea65ae5be353a00c2ea) · [Evidence checkpoint 2f3b956043d6](https://github.com/Eidosoma/Cells/commit/2f3b956043d6da2b2737402bc8f725a5b3d413a7)

## Biological evidence

**Not assessable.** Cis-minus-trans voltage at suppression of ATP-dependent membrane current for a known proton activity gradient and maintained hydrolysis free energy.

The Results give an approximate suppression voltage without an endpoint uncertainty. A separate vesicle experiment from the same investigator group supplied the one-proton coupling used for prediction. [Coupling assay](https://doi.org/10.1104/pp.95.1.242)

**Unit** mV

### briskin1995_pump_suppression@1

Red-beet plasma membrane H⁺-ATPase in a planar bilayer. Cis pH 7.5, trans pH 5.0. Nominal ATP/ADP/Pi were 0.5/20/40 mM. Figure 6 and equations 2–3, p. 397. The abstract reports approximately −149 mV. [Briskin, Basu and Assmann (1995)](https://doi.org/10.1104/pp.108.1.393)

- **Evidence role** descriptive
- **Evaluation** Current suppression with a 2.5-unit opposing pH gradient
- **Excluded** The 1.09 H⁺/ATP ratio inferred using this endpoint
- **Observed** -147 mV
- **Predicted** -171.66 mV

No uncertainty or replicate count is given for the voltage endpoint. The current approaches zero without a resolved negative branch. Free fuel activities and the bilayer assay temperature are unreported.

Using the authors’ hydrolysis estimate of −7.36 kcal/mol and their 59 mV per pH unit, the compiled pump stalls 24.66 mV more negative than the Results value. The voltage was not used to set any input. [Dataset manifest](../checks/data/briskin1995_pump_stall.json) · [Comparison verdict](../PROGRESS.md#atp-cargo-stall)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

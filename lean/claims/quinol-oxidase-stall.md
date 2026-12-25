<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Stall voltage, pH difference and quinone ratio in the quinol oxidase machine

At positive capacity, the quinol oxidase cycle has a unique positive Q/QH₂ ratio at zero net turnover. With outward proton count h > 0, either voltage or ΔpH can also set stall. With h = 0 neither controls the zero. Quadrupling oxygen while doubling Q/QH₂ preserves stall for every h.

## Assumptions

- Use cells.machine.quinol_oxidase@1 with the four-electron cycle, implicit unit-activity water and h from 0 through 12. Count total outward proton equivalents per O₂, including charge separation by chemistry on opposite sides.
- All free activities are positive in a common standard frame. Standard chemical potentials are in RT units. Use the same proton reference on both sides. V and ΔpH both mean N minus P, with β = F/(RT) > 0.
- At fixed composition a change δ in ΔpH is compensated by a voltage change δ ln(10)/β. A change in reference concentration requires shifting standard potentials consistently.
- The exact proof assumes a positive kinetic prefactor. Finite arithmetic, site occupancy dynamics and the effective coupling of a particular enzyme require separate checks.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.QuinolOxidase.from_free_concentrations](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L23)
- [CellsProofs.Chemistry.QuinolOxidase.reference_change](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L37)
- [CellsProofs.Chemistry.QuinolOxidase.stall_voltage_iff](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L44)
- [CellsProofs.Chemistry.QuinolOxidase.stall_delta_pH_iff](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L52)
- [CellsProofs.Chemistry.QuinolOxidase.stall_ratio_iff](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L61)
- [CellsProofs.Chemistry.QuinolOxidase.matched_clamps](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L76)
- [CellsProofs.Chemistry.QuinolOxidase.fourfold_oxygen](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L84)
- [CellsProofs.Chemistry.QuinolOxidase.neutral_stall_iff](../CellsProofs/Chemistry/QuinolOxidaseMachine.lean#L98)

Direct proof subject `cells.cycle.quinol_oxygen_proton_cycle@1`

Proof sources [Imported Cells four-electron stall criterion](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/lean/CellsProofs/Chemistry/RespiratoryQuinone.lean#L61) · [Imported Mathlib Real.log_div for the free activities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129) · [Imported Mathlib Real.log_pos for the pH scale](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L167) · [Imported Mathlib Real.exp_log for a positive ratio](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Imported Mathlib Real.log_exp for the converse](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L70)

Uses [Oxygen load shifts quinol-oxidase stall according to outward proton count](quinol-oxygen-proton.md)

## Numerical comparison

**Checked.** All 52 analytical settings matched a 60-digit row sum, including eight refusals of voltage and pH roots at h = 0. All 90 clamped states passed on NumPy and compiled CPU JAX. Across 54 stall states the absolute net rate was below 7.81 × 10⁻¹² of the forward rate. Halving or doubling Q alone gave opposite directions. The two non-E. coli presets used synthetic potentials.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.quinol_oxygen_proton_cycle@1`, `cells.binding.rapid_binding@1`

[Declared presets](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/machines/quinol_oxidase.py#L65) · [Stall voltage](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/machines/quinol_oxidase.py#L400) · [Stall ΔpH](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/machines/quinol_oxidase.py#L461) · [Stall Q/QH₂ ratio](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/machines/quinol_oxidase.py#L516) · [Population and vesicle assembly](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/machines/quinol_oxidase.py#L602) · [Vesicle definition](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/machines/quinol_oxidase.py#L774) · [Standard potentials and reference shift](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/registry/species_registry.py#L1679) · [Four-electron cycle](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/laws/cycles/quinol_oxygen_proton_cycle.py#L47) · [Stage free concentrations](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/models/surface_pump_v3.py#L2159) · [Rates and material rows](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/kinds/transporter.py#L4773) · [Machine proofs](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/QuinolOxidaseMachine.lean) · [Cycle proofs](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/RespiratoryQuinone.lean) · [Oxygen pulse records](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/data/quinol_oxidase_machine.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/quinol_oxidase_machine.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-quinol)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

## Biological evidence

**Open.** Locate the zero of net oxygen turnover and its two neighboring signs under a matched voltage, pH or Q/QH₂ clamp.

- [The E. coli cytochrome d pathway releases proton equivalents to the outside during forward quinol oxidation.](../WET_LAB_EVIDENCE.md#pair-bd-outward-protons) · Supported by both studies

E. coli cytochrome d studies support outward release during forward turnover. None measured the predicted stall. The older experiments have limited isoform specificity.

**Unit** H⁺ equivalents per O₂

### miller1985_ec_d_pulse@1

E. coli cytochrome d vesicles released protons externally. The raw range was 0.6–1.2 H⁺ per oxygen atom. Abstract, PMID 2414286. [Miller and Gennis (1985)](https://doi.org/10.1016/S0021-9258(17)38675-1)

- **Evidence role** descriptive

The orientation-corrected estimate was 1.7 ± 0.2 per oxygen atom. The abstract supplies no error convention.

This gives 3.4 ± 0.4 outward equivalents per O₂ after correction. The sign is supported directly. [Dataset manifest](../checks/data/quinol_oxidase_machine.json) · [Comparison verdict](../PROGRESS.md#d563-bd-pulses)

### verkhovskaya1992_ec_d_pulse@1

Oxygen pulses in GO 104 spheroplasts with the upstream proton-translocating enzyme inhibited gave about one outward H⁺ per electron at acidic to neutral pH. Fig. 7A–B, squares. [Verkhovskaya et al. (1992)](https://doi.org/10.1016/S0021-9258(18)42076-5)

- **Evidence role** descriptive

Approximate value from the text. The extrapolated ratio falls in alkaline medium. Panel B corrects for backflux in the same measurements.

The near-neutral value corresponds to about four outward equivalents per O₂. The experiments do not locate a turnover zero. [Dataset manifest](../checks/data/quinol_oxidase_machine.json) · [Comparison verdict](../PROGRESS.md#d563-bd-pulses)

### borisov2011_ec_bd1_pulse@1

In MB30 spheroplasts with bd-I as sole terminal oxidase, the external pH response gave 1.00 ± 0.07 H⁺ per electron. Fig. 3A and accompanying text. [Borisov et al. (2011)](https://doi.org/10.1073/pnas.1108217108)

- **Evidence role** descriptive

Twelve measurements across two preparations. The paragraph does not specify the spread statistic.

This converts to 4.00 ± 0.28 outward equivalents per O₂. The study shares authors with both earlier reports. Panel B concerns bd-II. [Dataset manifest](../checks/data/quinol_oxidase_machine.json) · [Comparison verdict](../PROGRESS.md#d563-bd-pulses)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

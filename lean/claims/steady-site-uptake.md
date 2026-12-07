<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Steady site occupancy gives the saturable import rate

At fixed free ligand and epoch multipliers, balanced occupancy gives exactly the reduced patch uptake. Away from balance, the signed difference between explicit and reduced uptake is proportional to the instantaneous change in bound sites.

## Assumptions

- One ligand occupies one site. A patch has positive area and fixed positive capacity S = free + bound. Its external concentration c is nonnegative.
- In an active binding epoch, a = m_b k_on > 0, i = m_i k_int ≥ 0 and ℓ = m_b k_off + i > 0. The engine uses K_M = ℓ/a and V_max = i S/area.
- The steady formula assumes dB/dt = a c (S − B) − ℓ B = 0. For general B the uptake error is −i (dB/dt)/(a c + ℓ). Predicting a full finite-volume trajectory also requires the reduction’s relaxation and pool-size conditions.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.SingleSite.steady_site_uptake](../CellsProofs/Chemistry/SingleSiteBinding.lean#L39)
- [CellsProofs.Chemistry.SingleSite.uptake_departure](../CellsProofs/Chemistry/SingleSiteBinding.lean#L52)

Direct proof subject `cells.operator_representation.site_uptake_saturable_sink@1`

Proof sources [Cells specializes its local kinetic occupancy theorem](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/lean/CellsProofs/Chemistry/SingleSiteBinding.lean#L19) · [ATOMS Lab Langmuir derivation adapted in that local theorem](https://github.com/ATOMSLab/LeanChemicalTheories/blob/00841fedb86c0af282f515eda7e83a525a42e048/src/adsorption/langmuir_kinetics.lean)

Uses [One-site binding follows the free ligand concentration](single-site-binding.md) · [Competing binding sites retain capacity through an SSPRK step](site-occupancy-stages.md) · [Saturable uptake from a finite pool conserves neutral solute](saturable-species-exchange.md)

## Numerical comparison

**Checked.** Three engine checks passed. The active epochs gave K_M of 0.003, 0.005 and 0.009 mM, and the idle epoch gave zero maximum uptake. Explicit and reduced patch amounts stayed within twice the declared epsilon cap relative to the starting external amount. The reduced patch took up over 5% of that amount.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.model.resolved_pump_tissue@3`, `cells.operator_representation.site_uptake_saturable_sink@1`

**Operators** `cells.operator.site_occupancy@1`, `cells.operator.scheduled_species_exchange@1`

[Epoch parameters and units](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/src/cells/laws/representations/site_uptake_saturable_sink.py#L477) · [Lowering to an import route](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/src/cells/laws/representations/site_uptake_saturable_sink.py#L612) · [Binding and internalisation rates](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/src/cells/operators/site_occupancy.py#L1376) · [Finite-pool saturable removal](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/src/cells/operators/species_exchange.py#L336) · [Four control epochs](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/tests/unit/test_site_occupancy.py#L1746) · [Mixed explicit and reduced patches](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/tests/unit/test_static_lod_site_sink_mixed.py#L70) · [Fully reduced run, zero-site cases and restart](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/tests/unit/test_static_lod_site_sink_runs.py#L122) · [Site and pool fixture](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/validation/tissue/site_occupancy_fixtures.py) · [Lean proof](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/CellsProofs/Chemistry/SingleSiteBinding.lean) · [Ligand observations and rate-fit provenance](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/checks/data/site_uptake_observations.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/tests/unit/test_static_lod_site_sink_mixed.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/PROGRESS.md#steady-site-uptake)

[Tested engine 850707327ed7](https://github.com/Eidosoma/Cells/commit/850707327ed7050ce68f3d2e9e920027523b2c6e) · [Evidence checkpoint 2219db61e2e6](https://github.com/Eidosoma/Cells/commit/2219db61e2e63b26c27df4e4b39242d138e5021e)

## Biological evidence

**Open.** Surface-bound ligand and internalised cargo after an external concentration change, with measured free ligand, capacity and independently determined rates in the same preparation.

- [One rapidly equilibrating site class with independently measured rates predicts uptake after a dose change.](../WET_LAB_EVIDENCE.md#pair-site-uptake-steady-occupancy) · Comparison unresolved

Measurements in two preparations resolve both ligand pools. The low-dose human fibroblast series shows a period of approximately steady surface binding. A held-out prediction of uptake through the initial transient remains open.

**Unit** Assay rates in min⁻¹. The engine uses mM and fmol/s.

### wiley1982_egf_surface_internal@1

Human fibroblasts at 37 °C with paired surface and internal EGF label. Figure 7 gives the 1 ng/mL time course. Figure 8 compares dose and surface label over the first 15 min. [Wiley and Cunningham (1982), Figs. 6–8](https://doi.org/10.1016/S0021-9258(18)34709-4)

- **Evidence role** calibration
- **Fit** Internal-to-surface time courses at the tested doses

For doses up to 1 ng/mL the reported mean was 0.157 min⁻¹ with SD 0.008 min⁻¹ across doses.

The 0.03 ng/mL surface pool was approximately steady and the fitted slope was 0.166 min⁻¹. The 1 ng/mL early slope was 0.153 min⁻¹. Surface clearance at higher doses limits a constant-occupancy interpretation. [Dataset manifest](../checks/data/site_uptake_observations.json) · [Comparison verdict](../PROGRESS.md#steady-site-uptake)

### felder1992_egf_surface_internal@1

Mouse fibroblasts expressing wild-type human EGF receptor at 37 °C, with paired surface and internal label. Figure 3, untreated wild-type series at 0.5, 3 and 18 nM. Table II gives the fitted internalisation rates. [Felder et al. (1992), Fig. 3 and Table II](https://doi.org/10.1083/jcb.117.1.203)

- **Evidence role** calibration
- **Fit** Joint uptake fits at all three nominal concentrations

The authors give parameter-fit uncertainties below 10% and agreement within 20% between repeat fits.

The fitted rates were 0.47, 0.29 and 0.20 min⁻¹ as dose rose. Two apparent affinity classes and the evolving surface pool limit transfer of one fitted rate across doses. [Dataset manifest](../checks/data/site_uptake_observations.json) · [Comparison verdict](../PROGRESS.md#steady-site-uptake)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

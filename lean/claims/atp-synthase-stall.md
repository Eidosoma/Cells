<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# ATP-synthase stall as proton count, ATP count and nucleotide load vary

At positive capacity the net ATP rate changes sign where the available proton work per turn equals the cost of making the ATP. Changing the cost per ATP by Δc shifts the stall drive per proton by (a/h)Δc for h translocated protons and a ATP per turn.

## Assumptions

- Tight coupling, positive free activities, temperature and active capacity, with positive integer proton count, ATP count and kinetic affinity share. N is the catalytic side. The signed voltage is V_N minus V_P.
- The one-ATP law absorbs water into its standard energy. The multi-ATP law books neutral water at P. With the same other potentials, the two stall conditions agree exactly when the added dimensionless water potential is zero. The pH clamp varies P at fixed free N-side proton concentration.
- For the wet-lab shifts, the N-side pH is fixed and the published nucleotide and phosphate concentrations stand in for free activities up to constant factors. The absolute standard reaction energy cancels in the difference.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ATPSynthase.charge_on_each_side](../CellsProofs/Chemistry/ATPSynthase.lean#L32)
- [CellsProofs.Chemistry.ATPSynthase.affinity_eq](../CellsProofs/Chemistry/ATPSynthase.lean#L36)
- [CellsProofs.Chemistry.ATPSynthase.one_atp_energy](../CellsProofs/Chemistry/ATPSynthase.lean#L42)
- [CellsProofs.Chemistry.ATPSynthase.rate_eq_fractional](../CellsProofs/Chemistry/ATPSynthase.lean#L46)
- [CellsProofs.Chemistry.ATPSynthase.one_atp_rate](../CellsProofs/Chemistry/ATPSynthase.lean#L50)
- [CellsProofs.Chemistry.ATPSynthase.stall_iff](../CellsProofs/Chemistry/ATPSynthase.lean#L53)
- [CellsProofs.Chemistry.ATPSynthase.active_stall](../CellsProofs/Chemistry/ATPSynthase.lean#L57)
- [CellsProofs.Chemistry.ATPSynthase.synthesis_iff](../CellsProofs/Chemistry/ATPSynthase.lean#L62)
- [CellsProofs.Chemistry.ATPSynthase.hydrolysis_iff](../CellsProofs/Chemistry/ATPSynthase.lean#L68)
- [CellsProofs.Chemistry.ATPSynthase.stall_shift](../CellsProofs/Chemistry/ATPSynthase.lean#L76)
- [CellsProofs.Chemistry.ATPSynthase.cost_shift](../CellsProofs/Chemistry/ATPSynthase.lean#L84)
- [CellsProofs.Chemistry.ATPSynthase.log_load_ratio](../CellsProofs/Chemistry/ATPSynthase.lean#L89)
- [CellsProofs.Chemistry.ATPSynthase.log_reaction_quotient](../CellsProofs/Chemistry/ATPSynthaseMachine.lean#L14)
- [CellsProofs.Chemistry.ATPSynthase.log_implicit_quotient](../CellsProofs/Chemistry/ATPSynthaseMachine.lean#L28)
- [CellsProofs.Chemistry.ATPSynthase.drive_from_free_protons](../CellsProofs/Chemistry/ATPSynthaseMachine.lean#L38)
- [CellsProofs.Chemistry.ATPSynthase.stall_voltage_iff](../CellsProofs/Chemistry/ATPSynthaseMachine.lean#L46)
- [CellsProofs.Chemistry.ATPSynthase.stall_delta_pH_iff](../CellsProofs/Chemistry/ATPSynthaseMachine.lean#L53)
- [CellsProofs.Chemistry.ATPSynthase.same_stall_iff_water_zero](../CellsProofs/Chemistry/ATPSynthaseMachine.lean#L63)
- [CellsProofs.Chemistry.MitochondrialStall.flux_eq_fractional](../CellsProofs/Chemistry/MitochondrialStall.lean#L38)

Direct proof subject `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, `cells.cycle.proton_coupled_multi_atp_synthase@1`

Proof sources [Mathlib finite geometric sum, specialized to the affinity-share prefactor](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GeomSum.lean#L239) · [Mathlib log of a product, specialized locally to the ATP reaction quotient](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Mathlib log of a positive ratio, specialized to the change in nucleotide load](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md) · [Mitochondrial cycles reverse at zero free energy and dissipate power in either direction](mitochondrial-stall-heat.md)

## Numerical comparison

**Checked.** On D552 all 30 configurations and 22 water and limit controls passed again. A separate yeast control at −180 mV verified that the helper and vesicle builder now share the N-side pH default of 7.4. The initial net flux magnitude was at most 10⁻¹² times the forward turnover.

All 36 compiled ATP-row zeros for 12 gears and three chemical conditions agreed within 6.7 × 10⁻¹³ mV. The material rows, moved charge, flux signs on each side and forward/reverse rate ratios agreed. Four engine thermodynamics and compiled-world controls passed. Two within-study changes in stall were also replayed at both gear ratios. On D539 the assembled machine passed all 30 initial-stage configurations and 22 controls, including the implicit and explicit water checks. Both focused engine tests passed.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, `cells.cycle.proton_coupled_multi_atp_synthase@1`, `cells.binding.rapid_binding@1`

[Shared pH defaults](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/machines/atp_synthase.py#L51) · [Stall pH difference](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/machines/atp_synthase.py#L436) · [Vesicle builder](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/machines/atp_synthase.py#L676) · [Machine registry](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/registry/machines.py#L492) · [Standard chemical potentials](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/registry/species_registry.py#L1679) · [Implicit-water cycle](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/cycles/proton_coupled_atp_synthase_stoichiometric.py#L106) · [Explicit-water cycle](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py#L114) · [Rapid binding](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/reactions/rapid_binding.py#L672) · [Buffered free concentrations](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/kinds/proton_buffer.py#L383) · [Composed stage read](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/models/surface_pump_v3.py#L2159) · [ATP row and cycle rates](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/kinds/transporter.py#L4773) · [Default pH and stall control](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_atp_synthase_machine.py#L350) · [Stall and water identities](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ATPSynthaseMachine.lean) · [Active cycle and affinity](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ATPSynthase.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/atp_synthase_machine.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.model.resolved_pump_composite@1`, `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, `cells.cycle.proton_coupled_multi_atp_synthase@1`

[One-ATP proton count, rows and kinetic factors](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/src/cells/laws/cycles/proton_coupled_atp_synthase_stoichiometric.py#L44) · [Multi-ATP rotor count, water row and affinity shares](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py#L44) · [Public cycle-mode and ATP-row readout](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/src/cells/kinds/transporter.py#L4548) · [Thermodynamic and planted-failure controls](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/tests/unit/test_cycle_kind.py#L5604) · [Compiled bioenergetic world](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/tests/unit/test_cycle_kind.py#L5964) · [Multi-ATP held and finite water](https://github.com/Eidosoma/Cells/blob/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c/tests/unit/test_cycle_kind.py#L6784) · [Synthase specialization](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/CellsProofs/Chemistry/ATPSynthase.lean) · [Positive geometric-sum prefactor](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/CellsProofs/Chemistry/MitochondrialStall.lean) · [Experimental conditions, endpoints and uncertainties](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/checks/data/atp_synthase_loads.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/checks/atp_synthase_stall.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2272788cefaa8e57b9ebcc0acf861fe1e19724e0/lean/PROGRESS.md#synthase-gear-stall)

[Tested engine de9bfe8a617f](https://github.com/Eidosoma/Cells/commit/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c) · [Evidence checkpoint 2272788cefaa](https://github.com/Eidosoma/Cells/commit/2272788cefaa8e57b9ebcc0acf861fe1e19724e0)

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.model.resolved_pump_composite@1`, `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, `cells.cycle.proton_coupled_multi_atp_synthase@1`, `cells.binding.rapid_binding@1`

[Machine, preparation references and stall helpers](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/machines/atp_synthase.py#L55) · [Machine registry](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/registry/machines.py#L492) · [Standard chemical potentials](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/registry/species_registry.py#L1679) · [Implicit-water cycle](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/laws/cycles/proton_coupled_atp_synthase_stoichiometric.py#L106) · [Explicit-water cycle](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py#L114) · [Rapid binding](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/laws/reactions/rapid_binding.py#L672) · [Buffered free concentrations](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/kinds/proton_buffer.py#L383) · [Composed stage read](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/models/surface_pump_v3.py#L2152) · [ATP row and one-way cycle rates](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/src/cells/kinds/transporter.py#L4737) · [Tissue, composite and restart controls](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/tests/unit/test_atp_synthase_machine.py#L36) · [Stall and water identities](https://github.com/Eidosoma/Cells/blob/831e2038009748b79fa15c1f0a6301fd39e35e78/lean/CellsProofs/Chemistry/ATPSynthaseMachine.lean) · [Active cycle and affinity](https://github.com/Eidosoma/Cells/blob/831e2038009748b79fa15c1f0a6301fd39e35e78/lean/CellsProofs/Chemistry/ATPSynthase.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/831e2038009748b79fa15c1f0a6301fd39e35e78/lean/checks/atp_synthase_machine.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/831e2038009748b79fa15c1f0a6301fd39e35e78/lean/PROGRESS.md#d539-atp-synthase)

[Tested engine 51a03e6bc112](https://github.com/Eidosoma/Cells/commit/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328) · [Evidence checkpoint 831e20380097](https://github.com/Eidosoma/Cells/commit/831e2038009748b79fa15c1f0a6301fd39e35e78)

## Biological evidence

**Mixed.** Change in the proton gradient or total proton-motive force at zero net ATP turnover after a within-preparation change in ATP/(ADP·Pi).

- [Raising the nucleotide load at fixed catalytic-side pH shifts zero net ATP turnover toward a larger proton-motive force.](../WET_LAB_EVIDENCE.md#pair-synthase-load-stall-direction) · Supported by both studies
- [Tight coupling of ten protons per three ATP puts the within-preparation stall shift within each experiment’s published endpoint resolution.](../WET_LAB_EVIDENCE.md#pair-synthase-ten-proton-stall-shift) · Different experimental results

Both studies support the shift toward greater driving force. Tight 10:3 coupling gives a shift inside the bacterial sign bracket and slightly below the corrected yeast endpoint-fit range. Both measurements infer stall from ATP rates. The paired proton flux is unmeasured.

**Unit** pH difference at fixed voltage or mV at fixed pH difference

### petersen2012_yeast_stall@1

Yeast mitochondrial F-type synthase in proteoliposomes, 23 °C, catalytic-side pH 8.38 and nominal lumen-minus-bath voltage +60 mV. Table S2, first and last nucleotide loads. Table S4, first and last uncorrected and corrected ATP-rate zeros. [Petersen et al. (2012), yeast series, Tables S2–S4](https://doi.org/10.1073/pnas.1202799109)

- **Evidence role** held out from fitting
- **Evaluation** Difference between the two interpolated zeros after the measured uncoupled-hydrolysis correction. Raw endpoints retained separately.
- **Excluded** Same-series apparent coupling and fitted standard energy.
- **Observed** 0.74 pH difference at fixed voltage or mV at fixed pH difference
- **Predicted** 0.6695295001244413 pH difference at fixed voltage or mV at fixed pH difference

Each corrected endpoint has a ±0.03 pH fit extent from interpolating the rates shifted by their SDs, three measurements per point. Combining endpoint limits gives +0.68 to +0.80 pH. Total uncertainty and covariance are unreported.

The structural 10:3 gear gives +0.6695 pH, 0.0105 pH below the endpoint range. The integer 3:1 law gives +0.7439 pH. The measured change before hydrolysis correction was +0.86 pH. [Dataset manifest](../checks/data/atp_synthase_loads.json) · [Comparison verdict](../PROGRESS.md#synthase-gear-stall)

### soga2017_bacillus_stall@1

Bacillus PS3 enzyme in proteoliposomes, 25 °C, catalytic-side pH 8.04 and lumen pH 6.98, with a potassium diffusion voltage. At fixed pH and ATP, ADP decreased from 640 to 20 µM. The adjacent mean ATP rates of opposite sign bracket each zero. [Soga et al. (2017), Table S2 rows 1 and 9 and Fig. S1A](https://doi.org/10.1073/pnas.1700801114)

- **Evidence role** held out from fitting
- **Evaluation** Change in total proton-motive force at interpolated zero net ATP rate and the bracket from sampled mean-rate signs.
- **Excluded** Same-series fitted slope 3.3 H⁺/ATP and fitted standard energy.
- **Observed** 25 pH difference at fixed voltage or mV at fixed pH difference
- **Predicted** 26.713108168640957 pH difference at fixed voltage or mV at fixed pH difference

At least three independent preparations per point. The adjacent mean-rate signs give a +20 to +30 mV shift bracket. Its width comes from the sampled voltage grid.

The structural 10:3 gear gives +26.71 mV against +25 mV interpolated. Both this and the 3:1 law at +29.68 mV fall inside the sampled bracket. [Dataset manifest](../checks/data/atp_synthase_loads.json) · [Comparison verdict](../PROGRESS.md#synthase-gear-stall)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

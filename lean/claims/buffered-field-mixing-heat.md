<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Equilibrating buffered parcels dissipates free energy at conserved ligand and binder totals

For ideal chemical forms at a common temperature, the free-energy loss on mixing equals the volume-weighted sum of divergences from each parcel to the final equilibrium. The loss is nonnegative. A parcel of positive volume at positive temperature contributes zero exactly when its free and bound concentrations already match the destination.

## Assumptions

- All parcels share an ideal concentration standard and standard chemical potentials. Source form concentrations are nonnegative and each destination form in the sum has positive concentration.
- Volume fractions are nonnegative and sum to one. At the destination, each conserved component equals the weighted starting total and the species chemical potentials are linear combinations of component potentials.
- The numerical specialization uses one monoprotic binder, positive amounts, fixed temperature, equal voxel volumes and local mass-action equilibrium.

## Lean proof

**Proved**

- [CellsProofs.Tissue.BufferedFieldMixing.divergence_nonneg](../CellsProofs/Tissue/BufferedFieldMixing.lean#L27)
- [CellsProofs.Tissue.BufferedFieldMixing.divergence_eq_zero](../CellsProofs/Tissue/BufferedFieldMixing.lean#L32)
- [CellsProofs.Tissue.BufferedFieldMixing.energy_difference](../CellsProofs/Tissue/BufferedFieldMixing.lean#L46)
- [CellsProofs.Tissue.BufferedFieldMixing.equilibrium_mixing](../CellsProofs/Tissue/BufferedFieldMixing.lean#L75)
- [CellsProofs.Tissue.BufferedFieldMixing.weighted_heat_nonneg](../CellsProofs/Tissue/BufferedFieldMixing.lean#L98)
- [CellsProofs.Tissue.BufferedFieldMixing.monoprotic_bound_potential](../CellsProofs/Tissue/BufferedFieldMixing.lean#L105)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib klFun_nonneg and klFun_eq_zero_iff, imported and specialized to each present chemical form](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145-L148) · [Cells single-species ideal free energy and relative-energy expansion, imported into the buffered proof](../CellsProofs/Tissue/ContinuumFieldExchange.lean)

Uses [Simultaneous returns can release heat at unchanged voxel stock](overlapping-field-heat.md)

## Numerical comparison

**Checked.** [On D606](../PROGRESS.md#d606-field), all 22 CPU heat observations passed again. Both orders and both backends recovered the smaller 3 × 2⁻⁵⁵ fmol return as well as the larger control, with unchanged total buffer.

The D552 replay passed all eight heat cases. Four controls at the smallest positive target refused and rolled back. The four larger controls returned the expected amount.

All 22 NumPy and compiled CPU JAX observations passed eight cases against a 90-digit equilibrium and energy reference. The largest per-port heat error was below 3.56 × 10⁻¹⁵ pJ. Returning an unchanged stage or using a single voxel gave zero heat exactly. In a heterogeneous field a deliberately ligand-proportional debit gave −0.629984 pJ, while the Cells fractional-volume return gave +1.398837 pJ. Extreme depletion is recorded with the shared-voxel endpoint claim.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Buffer equilibrium](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L3350) · [Speciation divergence](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L3419) · [Buffered return](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L4103) · [Buffered operator](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/operators/continuum_field_exchange.py#L4927) · [Buffered fixture](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/tests/unit/test_species_exchange.py#L1402) · [Two-word withdrawal-first return](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L2630-L2761) · [Equilibrated mixing proof](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/BufferedFieldMixing.lean) · [Declared synthetic cases and measurements](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/data/buffered_field_mixing.json) · [Two-word return assumptions](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/SplitReturns.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-field) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/buffered_field_mixing.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-field)

[Tested engine 1e8646121953](https://github.com/Eidosoma/Cells/commit/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Buffer equilibrium](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L3069) · [Speciation divergence](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L3138) · [Buffered return](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L3822) · [Buffered operator](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L4927) · [Buffered fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L2726) · [Equilibrated mixing proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/BufferedFieldMixing.lean) · [Declared synthetic cases and measurements](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/buffered_field_mixing.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/buffered_field_mixing.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Equilibration of buffered species](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L2625) · [Speciation divergence](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L2707) · [Buffered field return and per-port heat](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L3367) · [Rounded debits and positivity check](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L3516) · [Buffered composite operator](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/operators/continuum_field_exchange.py#L4004) · [Public field fixture](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/tests/unit/test_species_exchange.py#L2714) · [Equilibrated mixing proof](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/CellsProofs/Tissue/BufferedFieldMixing.lean) · [Declared synthetic cases and measurements](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/checks/data/buffered_field_mixing.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/checks/buffered_field_mixing.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/PROGRESS.md#fr84-buffered-field-mixing)

[Tested engine a890f25777e9](https://github.com/Eidosoma/Cells/commit/a890f25777e975331012a699cb2eb6eea0a8cdc1) · [Evidence checkpoint 128f532d1fd5](https://github.com/Eidosoma/Cells/commit/128f532d1fd52132bca9266b76b7927db9bb806f)

## Biological evidence

**Not assessable.** Free-energy inventories, volumes and free and bound chemical concentrations before and after one isothermal mixing event.

- [The ideal chemical free energy falls by the amount Cells books when two buffered parcels mix and equilibrate at fixed total ligand and binder.](../WET_LAB_EVIDENCE.md#pair-buffered-field-mixing-energy) · Comparison unresolved

Two independent groups measured buffer thermodynamics. A same-event measurement of the Cells free-energy loss remains open.

**Unit** Energy for the mixing event in pJ, or molar energy with matched amounts

### fukada1998_buffer_ionization

Aqueous buffers at 25 °C in 0.1 M KCl. Aqueous buffer ionization data at 25 °C in 0.1 M KCl, also tabulated in NIST Tables 7.30 and 7.36. [Fukada and Takahashi (1998)](https://pubmed.ncbi.nlm.nih.gov/9779785/)

- **Evidence role** descriptive

The tabulated enthalpies and pK values describe separate buffer dissociations. No uncertainty for a two-parcel free-energy loss is available.

Dissociation enthalpy by calorimetry and pK by potentiometry. Glycerol 2-phosphate, second dissociation, −0.72 kJ/mol and pK 6.26. HEPES, +21.01 kJ/mol and pK 7.45. Initial and final species inventories and the free-energy loss of mixing two buffer portions are unavailable. [Dataset manifest](../checks/data/buffered_field_mixing.json) · [Comparison verdict](../PROGRESS.md#fr84-buffered-field-mixing)

### shoghi2009_acid_dissociation

Aqueous benzoic acid measured by calorimetry and potentiometry. Tables 2 and 5, benzoic acid in aqueous solution. [Shoghi et al. (2009)](https://doi.org/10.1016/j.jpba.2009.01.037)

- **Evidence role** descriptive

The printed uncertainties belong to the dissociation assays at their respective temperatures and ionic strengths.

At 25 and 35 °C calorimetry in 50 mM KCl gave dissociation enthalpies of +0.209 ± 0.008 and −0.125 ± 0.002 kcal/mol. Potentiometric pKa values of 4.24 ± 0.01 and 4.27 ± 0.01 were extrapolated to zero ionic strength at 25.1 and 34.4 °C. The measurements use distinct assays and ionic strengths. They do not give the free-energy change for the Cells mixing event. [Dataset manifest](../checks/data/buffered_field_mixing.json) · [Comparison verdict](../PROGRESS.md#fr84-buffered-field-mixing)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Liquid replacement during binding and uptake

A well-mixed equal-volume exchange samples only free ligand. Through any sequence of such events and outward-site uptake intervals, the well, surface, cell and collected amounts minus the supply preserve the initial ligand total. The site and cell amounts persist through a complete replacement.

## Assumptions

- At each instantaneous event a fraction f of the well goes to a sink and the same volume enters from a supply. The incoming concentration times the full well volume gives b in fmol. No continuous flow, other transport, degradation or recycling is included.
- The net amount bound is binding less release. Internalisation moves ligand from occupied sites into the cell and is counted only once. No site stripping occurs during replacement.
- The positivity result uses 0 < f ≤ 1, positive initial and inlet amounts and the three local loss guards. Inventory conservation itself is algebraic. The event-order comparison holds the binding increment fixed.

## Lean proof

**Proved**

- [CellsProofs.Tissue.WashUptake.replace_total](../CellsProofs/Tissue/WashUptake.lean#L35)
- [CellsProofs.Tissue.WashUptake.sites_total](../CellsProofs/Tissue/WashUptake.lean#L39)
- [CellsProofs.Tissue.WashUptake.history_total](../CellsProofs/Tissue/WashUptake.lean#L54)
- [CellsProofs.Tissue.WashUptake.whole_replacement](../CellsProofs/Tissue/WashUptake.lean#L61)
- [CellsProofs.Tissue.WashUptake.order_difference](../CellsProofs/Tissue/WashUptake.lean#L68)
- [CellsProofs.Tissue.WashUptake.two_washes](../CellsProofs/Tissue/WashUptake.lean#L76)
- [CellsProofs.Tissue.WashUptake.protected_gain](../CellsProofs/Tissue/WashUptake.lean#L84)
- [CellsProofs.Tissue.WashUptake.positive_after_step](../CellsProofs/Tissue/WashUptake.lean#L92)

Direct proof subject `cells.operator.liquid_routing@1`, `cells.operator.site_occupancy@1`

Proof sources [Imported Cells fixed-volume inventory](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/lean/CellsProofs/Tissue/CompartmentWash.lean#L18) · [Imported Cells positive mixing and whole wash](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/lean/CellsProofs/Tissue/CompartmentWash.lean#L32) · [Imported Cells guarded SSPRK(3,3) bound](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/lean/CellsProofs/Chemistry/SiteOccupancy.lean#L41)

Uses [A partial wash dilutes free tracer and preserves its inventory](compartment-wash.md) · [Competing binding sites retain capacity through an SSPRK step](site-occupancy-stages.md)

## Numerical comparison

**Checked.** On published Cells, 75%, 100% and 90% liquid replacements left site fields and cell stocks unchanged at each event. The largest inventory residual was below 2.60 × 10⁻¹⁷ fmol and site capacity closed exactly. After full replacement, release from occupied sites raised free ligand about 50-fold in 10 ms. [Event and uptake results](../PROGRESS.md#division-and-wash)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.liquid_routing@1`, `cells.operator.site_occupancy@1`

[Equal-volume replacement test](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/liquid_routing.py#L1135) · [Admission beside uptake](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/liquid_routing.py#L1164) · [Instantaneous liquid transfer](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/liquid_routing.py#L2069) · [Site half-step](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/site_occupancy.py#L1803) · [Event controls](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/definitions/pump_composite_spec.py#L629) · [Finite well and site parameters](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_liquid_routing_wash_form.py#L1009) · [Well construction](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/validation/tissue/secreted_species_fixtures.py#L95) · [Site population](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/validation/tissue/site_occupancy_fixtures.py#L27) · [Replacement and uptake identities](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/WashUptake.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/wash_uptake.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#division-and-wash)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Open.** Resolve free well, removed, supplied, surface and intracellular ligand at the event and during subsequent uptake.

- [Surface and intracellular transferrin are both detectable after removal of the labelled medium.](../WET_LAB_EVIDENCE.md#pair-wash-transferrin-pools) · Supported by both studies

Both assays resolve surface and intracellular transferrin after washing. Their denominators and chase times differ. Neither isolates an instantaneous, lossless exchange of the free solution.

**Unit** Percent of the stated study-specific label pool

### ghosh1995_surface_chase@1

Labelled transferrin in HEp2 cells after an acidic surface wash and neutral rinse. The figure caption and Methods differ on labelling time (1 and 2 hours). Fig. 3, terminal surface strip and intracellular radioactivity. [Ghosh and Maxfield (1995)](https://doi.org/10.1083/jcb.128.4.549)

- **Evidence role** descriptive

Four experiments, SEM bars. Fractions are approximate.

Surface label rose from about 2% of remaining cell-associated label at chase start to 5% by 5 min. Intracellular label persisted. An acid strip can itself release bound ligand. [Dataset manifest](../checks/data/division_and_wash.json) · [Comparison verdict](../PROGRESS.md#division-and-wash)

### zhang2012_tf_chase@1

Caco-2 cells after a 1 h pulse, a cold wash and 1 h of chase with excess unlabelled transferrin. Fig. 5A–B, native human transferrin and adjoining Results. [Zhang et al. (2012)](https://doi.org/10.1186/1472-6750-12-92)

- **Evidence role** descriptive

Means with SD bars, n = 3. The approximate fractions use the rounded text. The medium includes both intact and degraded label.

Of the initially endocytosed label, about 35% was on the surface, 35% intracellular and 30% in chase medium. That medium excludes the original wash effluent. [Dataset manifest](../checks/data/division_and_wash.json) · [Comparison verdict](../PROGRESS.md#division-and-wash)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

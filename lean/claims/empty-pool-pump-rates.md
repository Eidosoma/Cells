<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# The Na/K pump has defined directional rates at zero ion concentration

The closed-domain sodium–potassium pump has a strictly positive saturation denominator. Each directional rate is nonnegative and vanishes if a substrate that it consumes is absent. At zero external potassium the reverse direction can supply potassium, and its rate is continuous there. On the positive interior their difference equals the original mass-action expression.

## Assumptions

- The four ion concentrations are nonnegative and both ion saturation constants are strictly positive. The capacity and availability factor is nonnegative. Maintained fuel and finite voltage give a positive thermodynamic factor.
- Strict reverse flow into an empty external potassium pool requires positive external sodium, internal potassium, and an enabled pump. The rate proof concerns exact arithmetic and leaves step size and heat booking to their own checks.

## Lean proof

**Proved**

- [CellsProofs.Transport.ElectrogenicPumps.denominator_pos](../CellsProofs/Transport/ElectrogenicPumps.lean#L79)
- [CellsProofs.Transport.ElectrogenicPumps.directional_rates_nonneg](../CellsProofs/Transport/ElectrogenicPumps.lean#L84)
- [CellsProofs.Transport.ElectrogenicPumps.empty_substrate](../CellsProofs/Transport/ElectrogenicPumps.lean#L91)
- [CellsProofs.Transport.ElectrogenicPumps.continuous_external_k](../CellsProofs/Transport/ElectrogenicPumps.lean#L97)
- [CellsProofs.Transport.ElectrogenicPumps.reverse_at_empty_external_k](../CellsProofs/Transport/ElectrogenicPumps.lean#L108)
- [CellsProofs.Transport.ElectrogenicPumps.interior_net](../CellsProofs/Transport/ElectrogenicPumps.lean#L116)

Direct proof subject `cells.cycle.nak_atp_mass_action_nonnegative@1`

Proof sources [Mathlib nonnegativity of a quotient, specialized on the physical domain](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L831) · [Mathlib continuity of division, specialized using the strictly positive denominator](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Algebra/GroupWithZero.lean#L192)

Uses [Stall voltages and net charge of the sodium–potassium and calcium pumps](electrogenic-pump-charge.md)

## Numerical comparison

**Checked.** Nine engine cases passed, including one-sided decimal rate controls, the positive-interior comparison, and an initially empty external potassium pool that filled in the compiled world. The host and device checks and restarts agreed. At a zero ion row the engine reports the affinity as undefined.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.model.resolved_pump_tissue@3`, `cells.cycle.nak_atp_mass_action_nonnegative@1`

[Closed-domain directional rates and signed net rate](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/laws/pumps/nak_atp_mass_action_nonnegative.py#L186) · [Decimal boundary oracle and interior comparison](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_kinetic_pump.py#L250) · [Empty extracellular potassium, restart and heat/work check](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_initially_empty_rows.py#L140) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_initially_empty_rows.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr59-empty-pump)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

## Biological evidence

**Open.** Directional ion flux at known maintained fuel and voltage with an initially empty, finite ion pool.

Reverse pump current and ATP isotope labelling have experimental support. Those assays leave the initially empty finite pool and its heat/work split open. [Reversed-pump evidence](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/lean/claims/electrogenic-pump-charge.md#biological-evidence)

**Unit** fmol/s and fmol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

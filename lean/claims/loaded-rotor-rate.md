<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A loaded rotor has one steady rate and its residual bounds rate error

The overdamped ion step solves j = j⁺(j) − j⁻(j). Its root lies between zero and the drag-free rate. For any trial rate, the magnitude of the exact equation residual bounds the distance to that root, in cycles per second per rotor.

## Assumptions

- The unloaded forward prefactor and drag coefficient are nonnegative. The load share lies in [0, 1]. Torque, voltage, temperature and concentrations are fixed during the rate evaluation.
- Forward and reverse rates are exponential in the load w₀ + r j. The bound uses the exact residual. Comparing a rounded solver residual also requires the engine’s evaluation-error allowance.

## Lean proof

**Proved**

- [CellsProofs.Transport.LoadedRotor.reverse_rate](../CellsProofs/Transport/LoadedRotor.lean#L20)
- [CellsProofs.Transport.LoadedRotor.netRate_antitone](../CellsProofs/Transport/LoadedRotor.lean#L29)
- [CellsProofs.Transport.LoadedRotor.residual_growth](../CellsProofs/Transport/LoadedRotor.lean#L38)
- [CellsProofs.Transport.LoadedRotor.rate_error_le_residual](../CellsProofs/Transport/LoadedRotor.lean#L46)
- [CellsProofs.Transport.LoadedRotor.exists_rate_in_bracket](../CellsProofs/Transport/LoadedRotor.lean#L60)
- [CellsProofs.Transport.LoadedRotor.existsUnique_rate](../CellsProofs/Transport/LoadedRotor.lean#L79)

Direct proof subject `cells.cycle.ion_rotary_step@1`

Proof sources [Mathlib intermediate value theorem, specialized to the two ends of the rate bracket](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Order/IntermediateValue.lean#L472) · [Mathlib exponential order, imported for the opposing rate slopes](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L308)

## Numerical comparison

**Checked.** Seven CPU float64 stage cases satisfied the residual bound against an 80-digit reference bracket. The largest absolute rate error was below 4.98 × 10⁻¹⁷ cycles/s. The compiled turned-rotor world passed its ledgers and restart check. The D459 v2 verdict and the D460 repair are recorded separately.

**Engine**

[One-way rates and stage solver](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/laws/mechanics/overdamped_rotor.py#L165) · [Ion step and direction](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/laws/cycles/ion_rotary_step.py#L1) · [Conversion from declared torque and drag to the root equation](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/kinds/transporter.py#L2668) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/checks/loaded_rotor.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#loaded-rotor-rate)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.model.resolved_pump_tissue@3`, `cells.cycle.ion_rotary_step@1`

**Operators** `cells.operator.cell_owned_compartments@1`

[Turned rotor at a finite compartment and restart](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_rotary_load_runs.py#L96) · [Independent 50-digit reference and load cases](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_cycle_kind.py#L3508) · [Loaded cycle readout](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/kinds/transporter.py#L2673) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_rotary_load_runs.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#loaded-rotor-rate)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

## Biological evidence

**Open.** Rates or angular speed under measured torque, drag and ion driving force in a specified preparation.

Bovine and ovine ATP synthase structures support an eight-subunit ring. The ovine model has shared template ancestry. A separate sodium-driven motor series links increasing prescribed drag to decreasing speed. Its load measurements leave this law’s numerical residual bound untested. [Rotor structures and provenance](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/lean/WET_LAB_EVIDENCE.md#pair-mammalian-rotor-coupling) · [Six finite-load observations](https://github.com/Eidosoma/Cells/blob/dc8532a69a4c05e95503b16705b9aa592fdffdd8/lean/PROGRESS.md#fr78-serial-rotor)

**Unit** cycles/s per rotor, rad/s and pN·nm

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Stall and speed under load for a two-step ion-driven rotor

For an active two-step rotor, net rate changes sign when work per step crosses the available ionic energy. At fixed drive its load derivative is strictly negative. For a single shaft, nonnegative viscous drag gives at most one steady rate, and increasing drag lowers a positive steady rate.

## Assumptions

- The effective capacity includes availability and the N-side inhibition factor. It is positive in the active results. At zero capacity the rate vanishes for every load.
- The two-step scheme transports one ion per mechanical step. Ionic concentrations, voltage, temperature, intermediate energy, drive split and opposing external torque are held fixed when varying drag. The single-shaft load is external work plus drag times rate.
- The ions-per-turn lower bound uses monovalent ion energy and turn work in the same units. Each experimental drive is assigned to a preparation and load condition.

## Lean proof

**Proved**

- [CellsProofs.Transport.SerialRotor.zero_capacity](../CellsProofs/Transport/SerialRotor.lean#L53)
- [CellsProofs.Transport.SerialRotor.detailed_balance](../CellsProofs/Transport/SerialRotor.lean#L56)
- [CellsProofs.Transport.SerialRotor.forward_iff](../CellsProofs/Transport/SerialRotor.lean#L61)
- [CellsProofs.Transport.SerialRotor.reverse_iff](../CellsProofs/Transport/SerialRotor.lean#L66)
- [CellsProofs.Transport.SerialRotor.stall_iff](../CellsProofs/Transport/SerialRotor.lean#L71)
- [CellsProofs.Transport.SerialRotor.loadShare_bounds](../CellsProofs/Transport/SerialRotor.lean#L76)
- [CellsProofs.Transport.SerialRotor.net_hasDerivAt](../CellsProofs/Transport/SerialRotor.lean#L83)
- [CellsProofs.Transport.SerialRotor.net_strictAnti](../CellsProofs/Transport/SerialRotor.lean#L103)
- [CellsProofs.Transport.SerialRotor.steady_rate_unique](../CellsProofs/Transport/SerialRotor.lean#L112)
- [CellsProofs.Transport.SerialRotor.steady_stall_iff](../CellsProofs/Transport/SerialRotor.lean#L123)
- [CellsProofs.Transport.SerialRotor.speed_decreases_with_drag](../CellsProofs/Transport/SerialRotor.lean#L133)
- [CellsProofs.Transport.SerialRotor.ions_per_turn_lower_bound](../CellsProofs/Transport/SerialRotor.lean#L146)

Direct proof subject `cells.cycle.ion_rotary_serial@1`

Proof sources [Mathlib exponential derivative, specialized to the load-dependent transition weight](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L248) · [Mathlib strictly decreasing functions from a negative derivative, applied to the net rate](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/MeanValue.lean#L467)

Uses [Free energy sets ATP-driven transport direction and stall](atp-cycle.md)

## Numerical comparison

**Checked.** All 60 compiled scalar controls passed. Against a 70-digit reference the maximum absolute rate error was below 5.72 × 10⁻¹⁶ cycles/s per rotor and the maximum relative load-slope error was below 5.48 × 10⁻¹⁶. The two coupled-world tests passed, including energy ledgers and restart. The compiled rate changed sign across the integer step counts bracketing each experimental central energy bound.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.model.resolved_pump_tissue@3`, `cells.cycle.ion_rotary_serial@1`

[Registered reversible two-step cycle and drive split](https://github.com/Eidosoma/Cells/blob/ffcb791aef76b195d2b1ac5ca9db5d3e94e2efda/src/cells/laws/cycles/ion_rotary_serial.py#L42) · [Shifted one-way rates and analytic load derivative](https://github.com/Eidosoma/Cells/blob/ffcb791aef76b195d2b1ac5ca9db5d3e94e2efda/src/cells/laws/mechanics/overdamped_rotor.py#L270) · [Single-shaft viscous root](https://github.com/Eidosoma/Cells/blob/ffcb791aef76b195d2b1ac5ca9db5d3e94e2efda/src/cells/laws/mechanics/overdamped_rotor.py#L303) · [Coupled-shaft benchmark and independent scalar root](https://github.com/Eidosoma/Cells/blob/ffcb791aef76b195d2b1ac5ca9db5d3e94e2efda/tests/unit/test_cycle_kind.py#L4249) · [Compiled buffered membrane, ledgers and restart](https://github.com/Eidosoma/Cells/blob/ffcb791aef76b195d2b1ac5ca9db5d3e94e2efda/tests/unit/test_rotary_load_free_rotors.py#L220) · [Lean proof of the load response](https://github.com/Eidosoma/Cells/blob/dc8532a69a4c05e95503b16705b9aa592fdffdd8/lean/CellsProofs/Transport/SerialRotor.lean) · [Finite-load figure readings, drive and stall provenance](https://github.com/Eidosoma/Cells/blob/dc8532a69a4c05e95503b16705b9aa592fdffdd8/lean/checks/data/lo2013_rotor_loads.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/dc8532a69a4c05e95503b16705b9aa592fdffdd8/lean/checks/serial_rotor.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/dc8532a69a4c05e95503b16705b9aa592fdffdd8/lean/PROGRESS.md#fr78-serial-rotor)

[Tested engine ffcb791aef76](https://github.com/Eidosoma/Cells/commit/ffcb791aef76b195d2b1ac5ca9db5d3e94e2efda) · [Evidence checkpoint dc8532a69a4c](https://github.com/Eidosoma/Cells/commit/dc8532a69a4c05e95503b16705b9aa592fdffdd8)

## Biological evidence

**Supported.** Increasing prescribed viscous load lowers forward speed in the sodium-driven single-stator series at one nominal ionic drive.

- [At mechanical stall the work per step equals the available energy per ion for a tightly coupled single-stator motor.](../WET_LAB_EVIDENCE.md#pair-serial-rotor-measured-stall-drive) · Comparison unresolved

In order of decreasing load the six speeds are about 9, 17, 41, 73, 111 and 209 Hz. The three largest loads have overlapping torque bars. Absolute speed, microscopic step count and stall torque at that sodium drive remain open.

**Unit** Hz, pN·nm per stator, mV and ions per turn

### lo2013_single_stator_sodium_load@1

The five polystyrene beads loaded a filament. The lightest probe was a gold particle on the hook. The single-stator speed comes from a speed distribution for each condition. Six black squares at pH 7.0 and 85 mM external sodium. Fig. S1 relates the loads to the speed distributions. Table S1 assigns −188 mV to this condition. [Lo, Sowa, Pilizota and Berry (2013), Fig. 3A, Fig. S1 and Table S1](https://doi.org/10.1073/pnas.1301664110)

- **Evidence role** descriptive

Approximate graph-reading precision is 1 Hz and 2 pN·nm. The Methods describe experimental speed and torque SDs. The polystyrene series had 30–50 cells per condition. Torque uses the measured speed, and the drive was estimated from earlier cell measurements.

The speed order agrees at all six loads without fitting motor parameters. Of 15 central torque pairs, 12 are ordered as predicted, two reverse and one ties. All three exceptions lie within the high-load plateau's overlapping torque bars. At 186 pN·nm and the nominal drive the energetic lower limit is 38.8 ions per turn. An integer coupling and a directly observed stall are unresolved. [Dataset manifest](../checks/data/lo2013_rotor_loads.json) · [Comparison verdict](../PROGRESS.md#fr78-serial-rotor)

### wang2022_proton_rotor_magnetic_stall@1

An independent laboratory used a proton-driven motor with calibrated magnetic countertorque. The magnetic load directly stopped rotation. Fig. 3 relates stall torque to stator count. Fig. 4 is a separate high-load bead assay. [Wang, Yue, Zhang and Yuan (2022), Figs. 2–3](https://doi.org/10.1128/mbio.00782-22)

- **Evidence role** descriptive

Twenty motors contributed. The fitted stall torque per stator was 249.7 ± 37.4 pN·nm.

These records establish a mechanical stall for the proton preparation. An independent coupling and drive measured on the same sodium preparation would be needed to score its predicted stall. [Dataset manifest](../checks/data/lo2013_rotor_loads.json) · [Comparison verdict](../PROGRESS.md#fr78-serial-rotor)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

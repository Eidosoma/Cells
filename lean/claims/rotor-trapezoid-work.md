<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A common trapezoid preserves rotor work and nonnegative drag heat

External work and the turning population’s work add to viscous heat. Applying the same trapezoid to all three powers preserves that balance through a reversal. With positive count, drag and duration, drag heat is zero exactly when both sampled speeds are zero.

## Assumptions

- The rotor is overdamped. At each endpoint its speed is the signed angular step times cycles per second. Thermal energy is positive and the population and external torque use the same sign convention.
- Drag power is N γ ω², with the pN·nm to pJ conversion included. Both works and the heat use the same controls, endpoints and duration. The zero-heat criterion concerns the two endpoint samples.

## Lean proof

**Proved**

- [CellsProofs.Transport.LoadedRotor.turned_power_balance](../CellsProofs/Transport/LoadedRotor.lean#L90)
- [CellsProofs.Transport.LoadedRotor.trapezoid_work_heat](../CellsProofs/Transport/LoadedRotor.lean#L103)
- [CellsProofs.Transport.LoadedRotor.trapezoid_drag_nonneg](../CellsProofs/Transport/LoadedRotor.lean#L110)
- [CellsProofs.Transport.LoadedRotor.trapezoid_drag_zero_iff](../CellsProofs/Transport/LoadedRotor.lean#L118)

Direct proof subject `cells.cycle.ion_rotary_step@1`

Proof sources [Mathlib square nonnegativity, applied to both endpoint speeds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L685)

Uses [A loaded rotor has one steady rate and its residual bounds rate error](loaded-rotor-rate.md)

## Numerical comparison

**Checked.** Eight CPU float64 steps crossed stall. All drag-heat increments were positive. Reconstructing from the observed endpoint speeds gave maximum errors below 9.31 × 10⁻²⁵ pJ for drag heat, 2.07 × 10⁻²⁵ pJ for external work and 6.86 × 10⁻²² pJ for population work. Squaring the averaged speed missed a step by 3.29 × 10⁻¹¹ pJ.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.cycle.ion_rotary_step@1`

[Signed rate under load](https://github.com/Eidosoma/Cells/blob/a1053a285097d6f695122f724fd945389357a775/src/cells/laws/mechanics/overdamped_rotor.py#L197) · [Conversion to speed, heat and work](https://github.com/Eidosoma/Cells/blob/a1053a285097d6f695122f724fd945389357a775/src/cells/kinds/transporter.py#L2751) · [Common endpoint booking](https://github.com/Eidosoma/Cells/blob/a1053a285097d6f695122f724fd945389357a775/src/cells/models/surface_pump_v3.py#L4063) · [Host reference and missing-companion control](https://github.com/Eidosoma/Cells/blob/a1053a285097d6f695122f724fd945389357a775/tests/unit/test_cycle_kind.py#L4091) · [Lean proof](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/CellsProofs/Transport/LoadedRotor.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/checks/rotor_trapezoid.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2219db61e2e63b26c27df4e4b39242d138e5021e/lean/PROGRESS.md#rotor-trapezoid-work)

[Tested engine a1053a285097](https://github.com/Eidosoma/Cells/commit/a1053a285097d6f695122f724fd945389357a775) · [Evidence checkpoint 2219db61e2e6](https://github.com/Eidosoma/Cells/commit/2219db61e2e63b26c27df4e4b39242d138e5021e)

## Biological evidence

**Open.** Synchronized angular speed, applied torque, drag or dissipated heat, and work delivered by the turning population through a reversal.

ATP synthase ring counts constrain ideal angular stoichiometry. A simultaneous measurement of the three energy terms at a controlled reversal remains open. [Structural evidence](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/lean/WET_LAB_EVIDENCE.md#pair-mammalian-rotor-coupling)

**Unit** rad/s, pN·nm and pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

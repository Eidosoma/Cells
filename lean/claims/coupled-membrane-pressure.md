<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Pressure work at a membrane switch and after restart

A pressure change from p to q at volume V contributes −(q − p)V to both energy and control work. For a pulse starting at volume V₁ and ending at V₂, the net control work is (q − p)(V₂ − V₁). Over a history, the energy changes from motion and pressure switches sum to the change in −pV.

## Assumptions

- Use the closed surface in `cells.model.coupled_membrane_transport@1`. The pressure difference is positive for higher internal pressure. Pressures are in pJ/µm³, volumes in µm³ and work in pJ.
- Pressure is held during each motion interval. At the event, evaluate both pressure energies at the volume just reached, with all other parameters and amounts fixed. Include every switch, even the last observation.
- The proof concerns the pressure term alone. A checkpoint may store the preceding pressure. An observation uses the new pressure and includes the work once. Whether the runner and its restart satisfy that convention is checked numerically.

## Lean proof

**Proved**

- [CellsProofs.Tissue.MembranePressure.event_balance](../CellsProofs/Tissue/MembranePressure.lean#L15)
- [CellsProofs.Tissue.MembranePressure.same_geometry](../CellsProofs/Tissue/MembranePressure.lean#L22)
- [CellsProofs.Tissue.MembranePressure.return_work](../CellsProofs/Tissue/MembranePressure.lean#L29)
- [CellsProofs.Tissue.MembranePressure.pressure_history](../CellsProofs/Tissue/MembranePressure.lean#L36)

Proof sources [Imported Mathlib Finset.sum_range_sub specialized to −pV](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L861) · [Cells pressure potential and work convention, proved locally](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md#L54)

## Numerical comparison

**Checked.** D563 reproduced all seven observations and four restart rows byte for byte. All seven D556 observations matched an independent determinant and volume-gradient calculation using the recorded tetrahedron positions. Four pressure changes left +0.0008143852 pJ of work. The largest work discrepancy was below 1.67 × 10⁻¹⁶ pJ. Adding the same work twice at any of the four switches failed the comparison. Restarting at the first return to zero reproduced the four remaining rows exactly. The separate disk checkpoint regression also passed.

**Engine** `cells.model.coupled_membrane_transport@1`

[Pressure potential](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/laws/mechanics/membrane_surface.py#L332) · [Right-continuous controls](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/definitions/coupled_membrane_spec.py#L876) · [Switch before motion](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/models/coupled_membrane_transport.py#L416) · [Observation at the event](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/models/coupled_membrane_transport.py#L1471) · [Checkpoint continuation](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/execution/runner.py#L487) · [Closed mesh fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/membrane/coupled_membrane_benchmarks.py#L51) · [Invalid-state controls](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_coupled_membrane_transport.py#L1198) · [Pressure jump and full history proofs](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Tissue/MembranePressure.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/membrane_pressure.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.coupled_membrane_transport@1`

[Pressure potential](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/laws/mechanics/membrane_surface.py#L332) · [Right-continuous controls](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/definitions/coupled_membrane_spec.py#L876) · [Control work before motion](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/models/coupled_membrane_transport.py#L416) · [Active observation parameters](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/models/coupled_membrane_transport.py#L1273) · [Energy difference at the observation](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/models/coupled_membrane_transport.py#L1371) · [Force and cumulative work](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/models/coupled_membrane_transport.py#L1410) · [Checkpoint continuation](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/execution/runner.py#L487) · [Closed model fixture](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/membrane/coupled_membrane_benchmarks.py#L51) · [Pressure schedule and disk restart](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_coupled_membrane_transport.py#L904) · [Pressure jump and full history proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/MembranePressure.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/membrane_pressure.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d556-pressure)

[Tested engine 14952fb602e7](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

## Biological evidence

**Open.** Measure the applied pressure and enclosed volume at each switch on one closed vesicle, with independent work measurements and controls for other changes in membrane energy.

**Unit** pJ/µm³, µm³ and pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

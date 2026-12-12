<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Signed face transfers close each voxel and finite reservoirs dissipate energy

Signed transfers across six faces plus the staged slot debits account for each voxel’s inventory change. In a closed neutral grid, convex explicit mixing and conservative implicit diffusion dissipate free energy with zero outer-boundary work, including the finite reservoirs. Positive storage at every voxel and reservoir makes the two-reservoir backward-Euler solve invertible, including when faces have zero conductance.

## Assumptions

- Discrete face signs point along each increasing coordinate. A positive slot debit removes stock from the voxel. Flux accounting also applies to buffered-grid readouts.
- Reservoir thermodynamics uses strictly positive neutral concentrations, fixed positive volumes and temperature, and nonnegative conductances and timestep. Explicit weights conserve volume and are convex. The implicit local balances include both face endpoints.

## Lean proof

**Proved**

- [CellsProofs.Tissue.ReservoirFaceBalance.voxel_balance](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L22)
- [CellsProofs.Tissue.ReservoirFaceBalance.slab_boundary](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L37)
- [CellsProofs.Tissue.ReservoirFaceBalance.closed_inventory](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L43)
- [CellsProofs.Tissue.ReservoirFaceBalance.explicit_heat](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L49)
- [CellsProofs.Tissue.ReservoirFaceBalance.explicit_closed](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L61)
- [CellsProofs.Tissue.ReservoirFaceBalance.interface_heat](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L82)
- [CellsProofs.Tissue.ReservoirFaceBalance.face_power](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L91)
- [CellsProofs.Tissue.ReservoirFaceBalance.implicit_heat](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L104)
- [CellsProofs.Tissue.ReservoirFaceBalance.reservoir_schur](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L131)
- [CellsProofs.Tissue.ReservoirFaceBalance.diffusion_posDef](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L151)
- [CellsProofs.Tissue.ReservoirFaceBalance.reservoir_det_pos](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L166)
- [CellsProofs.Tissue.ReservoirFaceBalance.reservoir_schur_solve](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L182)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Cells ideal mixing divergence imported for the explicit and implicit closed sweeps](../CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Cells proof reuses Mathlib positivity of relative entropy](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145) · [Imported Mathlib positivity of weighted matrix products](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L69) · [Imported Mathlib positivity of the determinant of a positive-definite matrix](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L478) · [Cells specialization of positive-definite Schur reduction](../CellsProofs/Transport/GrandResistance.lean#L47)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Equilibrating buffered parcels dissipates free energy at conserved ligand and binder totals](buffered-field-mixing-heat.md)

## Numerical comparison

**Checked.** Three-dimensional neutral and buffered voxel balances closed within 6.53 × 10⁻¹⁶ fmol, including a prescribed neutral port debit. Two-reservoir CPU kernels matched an independent dense increment solve within 1.57 × 10⁻¹⁶ fmol and a 90-digit energy calculation within 2.78 × 10⁻¹⁶ pJ. The macroscopic chamber retained both sub-ULP reservoir increments. In nine factor comparisons, both native inverse columns matched direct solves for the full voxel and reservoir system. The largest absolute entry of the reduced-system residual was below 3.34 × 10⁻¹⁶.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Neutral increment-form reservoir sweep](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/numerics/continuum_grid.py#L1030) · [Three-dimensional face readout](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/numerics/continuum_grid.py#L1623) · [Buffered face readout](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/numerics/continuum_grid.py#L5123) · [Composite operator half-step](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/operators/continuum_field_exchange.py#L4861) · [Precomputed two-reservoir inverse](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/numerics/continuum_grid.py#L489) · [Oriented transfers and closed grid heat](https://github.com/Eidosoma/Cells/blob/3fadaa005a6a424d659d92b42c60e0f4c3086931/lean/CellsProofs/Tissue/ReservoirFaceBalance.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3fadaa005a6a424d659d92b42c60e0f4c3086931/lean/checks/reservoir_faces.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3fadaa005a6a424d659d92b42c60e0f4c3086931/lean/PROGRESS.md#fr84-reservoir-solvability)

[Tested engine a028a1385a7a](https://github.com/Eidosoma/Cells/commit/a028a1385a7ad81a146d6fe6b5976e0c64b42227) · [Evidence checkpoint 3fadaa005a6a](https://github.com/Eidosoma/Cells/commit/3fadaa005a6a424d659d92b42c60e0f4c3086931)

## Biological evidence

**Open.** A synchronized inventory for the reservoirs and voxels, signed transfers at the same faces and interval debits at the ports.

**Unit** fmol per interval

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

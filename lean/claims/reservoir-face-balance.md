<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Signed face transfers close each voxel and finite reservoirs dissipate energy

Signed transfers across six faces plus the staged slot debits account for each voxel’s inventory change. In a closed neutral grid, convex explicit mixing and conservative implicit diffusion dissipate free energy with zero outer-boundary work, including the finite reservoirs.

## Assumptions

- Discrete face signs point along each increasing coordinate. A positive slot debit removes stock from the voxel. Flux accounting also applies to buffered-grid readouts.
- Reservoir thermodynamics uses strictly positive neutral concentrations, fixed positive volumes and temperature, and nonnegative conductances. Explicit weights conserve volume and are convex. The implicit local balances hold at both face endpoints, and the two-face elimination has nonzero determinant.

## Lean proof

**Proved**

- [CellsProofs.Tissue.ReservoirFaceBalance.voxel_balance](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L20)
- [CellsProofs.Tissue.ReservoirFaceBalance.slab_boundary](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L35)
- [CellsProofs.Tissue.ReservoirFaceBalance.closed_inventory](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L41)
- [CellsProofs.Tissue.ReservoirFaceBalance.explicit_heat](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L47)
- [CellsProofs.Tissue.ReservoirFaceBalance.explicit_closed](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L59)
- [CellsProofs.Tissue.ReservoirFaceBalance.interface_heat](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L80)
- [CellsProofs.Tissue.ReservoirFaceBalance.face_power](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L89)
- [CellsProofs.Tissue.ReservoirFaceBalance.implicit_heat](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L102)
- [CellsProofs.Tissue.ReservoirFaceBalance.reservoir_schur](../CellsProofs/Tissue/ReservoirFaceBalance.lean#L129)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Cells ideal mixing divergence imported for the explicit and implicit closed sweeps](../CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Cells proof reuses Mathlib positivity of relative entropy](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145)

Uses [Overlapping ports preserve positive stocks and share at most one voxel volume](overlapping-field-exchange.md) · [Equilibrating buffered parcels dissipates free energy at conserved ligand and binder totals](buffered-field-mixing-heat.md)

## Numerical comparison

**Checked.** Three-dimensional neutral and buffered voxel balances closed within 6.53 × 10⁻¹⁶ fmol, including a prescribed neutral port debit. Two-reservoir CPU kernels matched an independent dense increment solve within 1.57 × 10⁻¹⁶ fmol and a 90-digit energy calculation within 2.78 × 10⁻¹⁶ pJ. The macroscopic chamber retained both sub-ULP reservoir increments.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Neutral increment-form reservoir sweep](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/numerics/continuum_grid.py#L1030) · [Three-dimensional face readout](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/numerics/continuum_grid.py#L1623) · [Buffered face readout](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/numerics/continuum_grid.py#L5123) · [Composite operator half-step](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/continuum_field_exchange.py#L4861) · [Oriented transfers and closed grid heat](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Tissue/ReservoirFaceBalance.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/reservoir_faces.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr84-reservoir-faces)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** A synchronized inventory for the reservoirs and voxels, signed transfers at the same faces and interval debits at the ports.

**Unit** fmol per interval

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

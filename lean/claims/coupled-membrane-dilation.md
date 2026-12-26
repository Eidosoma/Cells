<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Chemical work during uniform membrane expansion

Scale the lengths of a closed membrane by r while keeping the amounts fixed. With bulk amount B and total surface amount S, the ideal chemical free energy changes by −RT (3B + 2S) ln r. The sum of each vertex position dotted with its chemical force is RT (3B + 2S).

## Assumptions

- Use the position step of `cells.model.coupled_membrane_transport@1`. The mesh is closed and consistently oriented with positive volume and positive active vertex areas. Under a uniform length scale r > 0 and translation, each dual area must scale by r². The mesh volume theorem gives the r³ factor.
- Each species amount in the bulk and at each vertex is fixed and nonnegative. Empty sites contribute zero. Reference densities are 1 fmol/µm³ in the bulk and 1 fmol/µm² on the surface. Temperature and standard potentials stay constant.
- For the force identity, the work along the dilation equals the negative derivative of the chemical energy. Exclude bending, elastic penalties and applied pressure.

## Lean proof

**Proved**

- [CellsProofs.Tissue.CoupledMembrane.resize](../CellsProofs/Tissue/CoupledMembrane.lean#L22)
- [CellsProofs.Tissue.CoupledMembrane.dilation](../CellsProofs/Tissue/CoupledMembrane.lean#L35)
- [CellsProofs.Tissue.CoupledMembrane.closed_mesh](../CellsProofs/Tissue/CoupledMembrane.lean#L52)
- [CellsProofs.Tissue.CoupledMembrane.dilation_derivative](../CellsProofs/Tissue/CoupledMembrane.lean#L64)
- [CellsProofs.Tissue.CoupledMembrane.force_moment](../CellsProofs/Tissue/CoupledMembrane.lean#L77)

Proof sources [Imported Mathlib Real.log_pow specialized to area and volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L270) · [Imported Mathlib Real.hasDerivAt_log specialized at unit scale](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Deriv.lean#L47) · [Imported Cells volume_similarity for the closed mesh](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/lean/CellsProofs/Tissue/TriangulatedMembrane.lean#L107)

Uses [Vertex areas and oriented volume of a triangulated membrane](triangulated-membrane-geometry.md)

## Numerical comparison

**Checked.** All 32 D563 records matched D556 byte for byte. The D556 replay produced identical output to D552 for all 32 cases. [Scheduled pressure work](coupled-membrane-pressure.md) has its own check at fixed geometry during a switch.

All 32 cases on two translated and scaled meshes passed on D552. NumPy and compiled CPU JAX agreed with the energy change within 3.56 × 10⁻¹⁵ pJ. The compiled force minus the force on the empty control gave the predicted moment within 7.11 × 10⁻¹⁵ pJ. A bulk-only formula missed all 16 cases with surface material. Transport between steps was outside this check.

**Engine** `cells.model.coupled_membrane_transport@1`

[Energy](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/laws/mechanics/coupled_membrane_surface.py#L449) · [Position potential](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/laws/mechanics/coupled_membrane_surface.py#L557) · [Force](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/laws/mechanics/coupled_membrane_surface.py#L570) · [Position step](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/models/coupled_membrane_transport.py#L416) · [Closed mesh fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/membrane/coupled_membrane_benchmarks.py#L51) · [Mesh construction](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/membrane/helfrich_benchmarks.py#L39) · [Chemical dilation and force moment](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Tissue/CoupledMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/coupled_membrane.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.coupled_membrane_transport@1`

[Full chemical energy](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/laws/mechanics/coupled_membrane_surface.py#L449) · [Geometric energy change](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/laws/mechanics/coupled_membrane_surface.py#L512) · [Coupled force](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/laws/mechanics/coupled_membrane_surface.py#L570) · [Volume and dual areas](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/laws/mechanics/membrane_surface.py#L132) · [Amounts held fixed in the position step](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/models/coupled_membrane_transport.py#L477) · [Model definition fixture](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/membrane/coupled_membrane_benchmarks.py#L51) · [Mesh fixture](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/membrane/helfrich_benchmarks.py#L39) · [Variational force control](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_coupled_membrane_transport.py#L252) · [Canonical moiety order](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/definitions/coupled_membrane_spec.py#L239) · [Checkpoint ledger checks](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/models/coupled_membrane_transport.py#L833) · [Snapshot reload](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_coupled_membrane_transport.py#L815) · [Planted ledger faults](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_coupled_membrane_transport.py#L1519) · [Periodic display seam control](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_coupled_membrane_transport.py#L1757) · [Chemical dilation and force moment](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/CoupledMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/coupled_membrane.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d556-pressure)

[Tested engine 14952fb602e7](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.coupled_membrane_transport@1`

[Full chemical energy](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/mechanics/coupled_membrane_surface.py#L449) · [Geometric energy change](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/mechanics/coupled_membrane_surface.py#L512) · [Coupled force](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/mechanics/coupled_membrane_surface.py#L570) · [Volume and dual areas](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/laws/mechanics/membrane_surface.py#L132) · [Amounts held fixed in the position step](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/models/coupled_membrane_transport.py#L475) · [Model definition fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/membrane/coupled_membrane_benchmarks.py#L51) · [Mesh fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/membrane/helfrich_benchmarks.py#L39) · [Variational force control](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_coupled_membrane_transport.py#L252) · [Chemical dilation and force moment](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/CoupledMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/coupled_membrane.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

## Biological evidence

**Open.** Measure reversible expansion work and both bulk and surface inventories for the same closed vesicle. Separate the mechanical work and check for loss or redistribution of solute during dilation.

**Unit** pJ, fmol and the dimensionless length ratio

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

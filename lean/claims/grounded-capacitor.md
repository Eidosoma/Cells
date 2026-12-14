<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A diagonal solve gives the full grounded capacitor voltages

When every patch has a fixed outside endpoint, the free cells have no off-diagonal coupling. The largest absolute entry of the full capacitance matrix equals its largest diagonal entry. The diagonal square-root factor reproduces the scaled dense reduction, and the resulting voltage correction is the unique solution of the original free charge equations with the prescribed fixed potentials.

## Assumptions

- Use finitely many cells, outside nodes and oriented patches. Each patch joins distinct endpoints and contributes C times its signed incidence vector times its transpose. Capacitances are nonnegative in F. Inactive patches contribute zero.
- Fix outside voltages, including the gauge references. At least one cell is free. Every free cell touches at least one active patch of positive capacitance. Parallel patches and shared fixed nodes are allowed in the proof.
- Scale by the maximum absolute entry before removing fixed rows and columns. Include inactive nodes among the fixed nodes. The right-hand side subtracts the charge due to the prescribed boundary vector before scaling.
- Charges are in C and potentials in V. The theorem concerns a single exact real solve. Engine admission is narrower above 64 nodes and requires decoupled components with one cell per gauge. Floating components and the sparse solver are outside this comparison.

## Lean proof

**Proved**

- [CellsProofs.Tissue.GroundedCapacitor.entry_bound](../CellsProofs/Tissue/GroundedCapacitor.lean#L33)
- [CellsProofs.Tissue.GroundedCapacitor.scale_eq](../CellsProofs/Tissue/GroundedCapacitor.lean#L42)
- [CellsProofs.Tissue.GroundedCapacitor.free_offdiag](../CellsProofs/Tissue/GroundedCapacitor.lean#L56)
- [CellsProofs.Tissue.GroundedCapacitor.free_positive](../CellsProofs/Tissue/GroundedCapacitor.lean#L67)
- [CellsProofs.Tissue.GroundedCapacitor.reduced_eq](../CellsProofs/Tissue/GroundedCapacitor.lean#L89)
- [CellsProofs.Tissue.GroundedCapacitor.weight_pos](../CellsProofs/Tissue/GroundedCapacitor.lean#L104)
- [CellsProofs.Tissue.GroundedCapacitor.factor_correct](../CellsProofs/Tissue/GroundedCapacitor.lean#L113)
- [CellsProofs.Tissue.GroundedCapacitor.pinned_iff](../CellsProofs/Tissue/GroundedCapacitor.lean#L133)
- [CellsProofs.Tissue.GroundedCapacitor.solve_iff](../CellsProofs/Tissue/GroundedCapacitor.lean#L162)
- [CellsProofs.Tissue.GroundedCapacitor.grounded_refresh](../CellsProofs/Tissue/GroundedCapacitor.lean#L177)

Proof sources [Imported Mathlib absolute sum bound for the scale proof](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234) · [Imported Mathlib positive definiteness of a diagonal matrix](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L362) · [Imported Mathlib diagonal product for the factorization](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Matrix/Mul.lean#L402) · [Imported Mathlib real square-root identity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Sqrt.lean#L128) · [Imported Mathlib diagonal matrix-vector product for the local voltage formula](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Matrix/Mul.lean#L653)

## Numerical comparison

**Checked.** Four layouts in NumPy and compiled CPU JAX agreed with independent unscaled charge solves within 1.39 × 10⁻¹⁷ V. A 62.5 mV reference shift agreed within 2.78 × 10⁻¹⁷ V. A free outside node made the forced diagonal approximation wrong by 31.25 mV. Cells chose the dense solve. Both backends flagged an uncovered cell and a negative patch hidden by a positive parallel patch.

**Engine** `cells.model.resolved_pump_tissue@3`

[Active patch matrix](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/pump_composite_adapter.py#L769) · [Dense and diagonal scale and factors](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/pump_composite_adapter.py#L792) · [Diagonal eligibility and invalid inputs](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/pump_composite_adapter.py#L802) · [Choice of field reduction](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/pump_composite_adapter.py#L829) · [Refresh on changed inputs](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/pump_composite_adapter.py#L883) · [Admission for changing field inputs](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/pump_composite_adapter.py#L910) · [Static check for the large grounded case](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/surface_field.py#L624) · [Solve for voltage relative to fixed nodes](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/surface_field.py#L708) · [Field layout](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/models/surface_tissue.py#L135) · [Bound tissue layout](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_pump_composite_adapter.py#L36) · [Grounded tissue fixture](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_pump_composite_adapter.py#L147) · [Grounded matrix and charge identities](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/GroundedCapacitor.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/grounded_capacitor.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#grounded-capacitor)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Open.** The equivalence of two solutions to the same electrical equations is mathematical. Testing the underlying capacitor model would require independent charges, capacitances and membrane voltages.

**Unit** F, C and V

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

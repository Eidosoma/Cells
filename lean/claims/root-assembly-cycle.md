<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Detecting a cycle in a connected assembly

The registered readout tests whether the number of set bond bits is at least the number of set occupied-site bits. For an admitted connected assembly, it returns true exactly when the occupied graph contains a cycle.

## Assumptions

- Each active bond names a distinct unordered pair of different occupied sites in the two 32-bit masks.
- All occupied sites belong to the component containing the root. Unused mask slots are clear.

## Lean proof

**Proved**

- [CellsProofs.Assembly.RootCycle.edge_count](../CellsProofs/Assembly/RootCycle.lean#L27)
- [CellsProofs.Assembly.RootCycle.index_iff_cycle](../CellsProofs/Assembly/RootCycle.lean#L41)

Direct proof subject `cells.assembly_observable.root_component_has_cycle@1`

Proof sources [Mathlib’s finite tree characterization and connected edge bound, imported and specialized to marked site and bond words](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Combinatorics/SimpleGraph/Acyclic.lean#L215-L230)

## Numerical comparison

**Checked.** All 3,963 admitted examples matched an independent traversal on NumPy and compiled CPU JAX, including 107 graphs with cycles. Changing ≥ to > missed 105. A pentagon plus an isolated site contains a cycle despite five edges and six sites. The host rejects this disconnected example.

**Engine** `cells.model.finite_bond_assembly@1`, `cells.assembly_observable.root_component_has_cycle@1`

[Registered population-count comparison](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/assembly_pool/observables.py#L83) · [Connectivity and mask admission](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/assembly_pool/engine.py#L46) · [Dodecahedron endpoints](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/assembly/graph.py) · [Union-find traversal and connected examples](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/tests/unit/test_assembly_pool.py#L285) · [Set bond bits and graph cycles](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/CellsProofs/Assembly/RootCycle.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/assembly_root_cycle.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/PROGRESS.md#root-assembly-cycle)

[Tested engine f8d84c32ea94](https://github.com/Eidosoma/Cells/commit/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a) · [Evidence checkpoint f4024db9f204](https://github.com/Eidosoma/Cells/commit/f4024db9f204c852fce946d48ebac8f3f5502b8f)

## Biological evidence

**Open.** Connectivity and cycles of an occupied graph. A biological effect of triggering a channel on cycle formation is a separate hypothesis.

**Unit** Boolean topology readout

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A fixed remainder determines the copy count at each site

At a fixed concentration, different integer counts give reconstructed remainders at least one quantum apart. Requiring the error from the seed remainder to be strictly less than half a quantum admits at most one final count. If concentration is unchanged, the strict quarter-quantum test passes exactly when the count is unchanged.

## Assumptions

- Use a positive constant quantum q in µM per copy. For concentration x in µM and nonnegative count n, the continuous remainder is x − nq.
- The remainder is frozen for this check. With changing volume, a varying quantum or a continuous source, the test would need its own update rule.
- Compare counts at each site. A connected group can conserve its sum even if two sites have opposite one-copy errors.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.DiscreteJump.rem_change](../CellsProofs/Chemistry/DiscreteJump.lean#L166)
- [CellsProofs.Chemistry.DiscreteJump.count_separation](../CellsProofs/Chemistry/DiscreteJump.lean#L173)
- [CellsProofs.Chemistry.DiscreteJump.frozen_unique](../CellsProofs/Chemistry/DiscreteJump.lean#L182)
- [CellsProofs.Chemistry.DiscreteJump.frozen_fixed_iff](../CellsProofs/Chemistry/DiscreteJump.lean#L194)

Proof sources [Specializes the local discrete remainder definition](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/lean/CellsProofs/Chemistry/DiscreteJump.lean#L19) · [Imported Mathlib Int.one_le_abs for a nonzero signed count difference](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Group/Unbundled/Int.lean#L83)

Uses [Energy of a discrete site transfer beside a continuous pool](jump-site-energy.md)

## Numerical comparison

**Checked.** The D575 CPU study audit accepted all seven unchanged controls and refused all seven one-copy transfers with unchanged concentrations. The two-site total alone would accept them. D573 accepted all 14 records. The test covers the stated frozen remainder and a fixed volume within each run.

**Engine**

[Study audit](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L4043) · [Integer copy check](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L4438) · [Connected sites](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L2830) · [Minimal swimmer](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L5277) · [Discrete jump fixture](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/tests/unit/test_cuda_fused_backend.py#L1725) · [Fixed continuous remainder at each site](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L4591) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Study audit](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/graph_ir.py#L4043) · [Integer copy check](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/graph_ir.py#L4358) · [Connected sites](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L2829) · [Minimal swimmer](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/graph_ir.py#L5142) · [Discrete jump fixture](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/tests/unit/test_cuda_fused_backend.py#L1591) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/PROGRESS.md#d573-site)

[Tested engine 8664dff1a06f](https://github.com/Eidosoma/Cells/commit/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) · [Evidence checkpoint 1dd794c768a9](https://github.com/Eidosoma/Cells/commit/1dd794c768a9606e3c7792f5172233f66ce813cb)

## Biological evidence

**Open.** Independently measure total amount, integer site counts and the continuous remainder in a fixed volume at both endpoints.

**Unit** µM and copies per site

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Copy conservation within each connected group of sites

Every discrete transfer preserves the integer sum in each connected group. Equal free energy can conceal an impossible transfer or even a missing copy.

## Assumptions

- Use the undirected graph on discrete slots with an edge per source and destination pair. The component mask has the same value at both ends of every channel. Smooth motion changes only the remainder.
- At equal total concentrations, two slots can exchange counts without changing their summed energy. For the one-copy loss, the continuous remainder is a positive multiple of q determined by a logarithmic equation.
- The invariant checks the integer inventory. Neither energy equality nor this inventory alone verifies an entire jump history.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.DiscreteJump.site_balance](../CellsProofs/Chemistry/DiscreteJump.lean#L22)
- [CellsProofs.Chemistry.DiscreteJump.component_balance](../CellsProofs/Chemistry/DiscreteJump.lean#L105)
- [CellsProofs.Chemistry.DiscreteJump.invisible_swap](../CellsProofs/Chemistry/DiscreteJump.lean#L117)
- [CellsProofs.Chemistry.DiscreteJump.invisible_loss](../CellsProofs/Chemistry/DiscreteJump.lean#L152)

Proof sources [Imported Mathlib intermediate_value_Ioo for the positive energy collision](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Order/IntermediateValue.lean#L537) · [Imported Mathlib Real.log_lt_sub_one_of_pos for the upper endpoint](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L242)

Uses [Energy of a discrete site transfer beside a continuous pool](jump-site-energy.md)

## Numerical comparison

**Checked.** D575 again checked integer totals in each connected group and returned all six expected decisions. It rejected the disconnected swap and single lost copy that D564 accepted at an energy residual of 5.42 × 10⁻²⁰ pJ each. All 128 unaltered CPU paths conserved the counts.

**Engine**

[Study audit](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L4043) · [Integer copy check](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L4438) · [Connected sites](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L2830) · [Minimal swimmer](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L5277) · [Discrete jump fixture](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/tests/unit/test_cuda_fused_backend.py#L1725) · [Fixed continuous remainder at each site](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L4591) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Discrete site specification](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L2664) · [Continuous remainder](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L3498) · [Site free energy](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L3535) · [CPU event heat](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4185) · [CPU step](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4306) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Study audit](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L4043) · [Integer copy check](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L4358) · [Connected sites](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2829) · [Minimal swimmer](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L5142) · [Discrete jump fixture](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/tests/unit/test_cuda_fused_backend.py#L1591) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-copies)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Discrete site specification](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2663) · [Continuous remainder](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L3449) · [Site free energy](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L3486) · [CPU event heat](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4136) · [CPU step](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4257) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-copies)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Study audit](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L4040) · [Copy validation and energy](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L4332) · [Minimal swimmer](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L5086) · [Jump channels](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2863) · [Existing test fixture](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/tests/unit/test_cuda_fused_backend.py#L1582) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-copy-audit)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

**Engine**

[Discrete site specification](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2654) · [Remainder and free energy](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3404) · [CPU event heat](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4085) · [CPU step](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4212) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Corresponding device source, read only](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/kernels/discrete_jump.cuh#L1076) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-jumps)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

## Biological evidence

**Open.** Independently count the total receptor pool and each modification state through the same stimulus interval.

- [An aspartate-family attractant shifts Tar toward higher methylation.](../WET_LAB_EVIDENCE.md#pair-tar-attractant-methylation) · Supported by both studies

Two laboratories report increased Tar methylation after attractant addition. The label and normalized lane measurements leave absolute receptor counts open.

**Unit** receptors per connected group

### lai2005_tar_modification@1

A 10 mM aspartate stimulus increased receptor methylation in cells expressing wild-type Tar as the sole receptor species. Fig. 4A, wild-type Tar control. [Lai and Hazelbauer (2005)](https://doi.org/10.1128/JB.187.15.5115-5121.2005)

- **Evidence role** descriptive

A representative time course and normalized initial rates from at least three independent experiments, with SD bars.

Pooled radiolabel establishes the direction. Relative expression and methylation rates do not measure all modification states over time. [Dataset manifest](../checks/data/receptor_modification.json) · [Comparison verdict](../PROGRESS.md#d564-receptors)

### lan2011_methylation_profile@1

After 1 mM MeAsp the relative population of Tar at higher methylation levels increased over a 600 s series. The mixed Tar/Tsr cells expressed CheR and constitutively active truncated CheB. Figs. 4A, 4C and 5A, from the same experiment. [Lan et al. (2011)](https://doi.org/10.1038/msb.2011.8)

- **Evidence role** descriptive

Fig. 5A gives SD bars. The gel and its quantification share a series.

Each lane was normalized to its own integral, and bands overlap. A lane total of one therefore cannot test absolute conservation. [Dataset manifest](../checks/data/receptor_modification.json) · [Comparison verdict](../PROGRESS.md#d564-receptors)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

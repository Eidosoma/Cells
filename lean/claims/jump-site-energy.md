<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Energy of a discrete site transfer beside a continuous pool

Each jump preserves the continuous remainders. The old source and new destination copy counts determine the signed site heat. Event and smooth secant heats telescope to the loss of site free energy.

## Assumptions

- Evolving Hook C uses x in µM, q > 0 in µM per copy and a strictly positive remainder x − qz. The scale for pJ is 0.001 times gibbs_scale.
- One source copy moves to a different destination. The source starts nonempty. The discrete energy uses the logarithm of the exact factorial. A single random event may have either heat sign.
- Continuous motion keeps the counts fixed. The endpoint identity applies to the site terms. Cofactors, port work and other energy stores require separate accounting.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.DiscreteJump.unchanged](../CellsProofs/Chemistry/DiscreteJump.lean#L27)
- [CellsProofs.Chemistry.DiscreteJump.one_copy](../CellsProofs/Chemistry/DiscreteJump.lean#L43)
- [CellsProofs.Chemistry.DiscreteJump.event_balance](../CellsProofs/Chemistry/DiscreteJump.lean#L57)
- [CellsProofs.Chemistry.DiscreteJump.reverse_heat](../CellsProofs/Chemistry/DiscreteJump.lean#L66)
- [CellsProofs.Chemistry.DiscreteJump.smooth_balance](../CellsProofs/Chemistry/DiscreteJump.lean#L77)
- [CellsProofs.Chemistry.DiscreteJump.path_balance](../CellsProofs/Chemistry/DiscreteJump.lean#L94)

Proof sources [Imported Mathlib Nat.factorial_succ for the one-copy potential](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Nat/Factorial/Basic.lean#L51) · [Imported Mathlib Real.log_mul for positive factors](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Imported Mathlib Finset.sum_range_sub' from the additive form of prod_range_div'](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L867)

## Numerical comparison

**Checked.** The CPU reference passed all 128 two-site cases with midpoint or RK3/Simpson integration. Against 70-digit decimal endpoint calculations the maximum absolute closure residual was 5.75 × 10⁻¹⁹ pJ or less. The discrete heat alone differed by at most 8.39 × 10⁻²⁰ pJ. CUDA kernels were inspected only.

**Engine**

[Discrete site specification](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L2664) · [Continuous remainder](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L3498) · [Site free energy](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L3535) · [CPU event heat](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4185) · [CPU step](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4306) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Discrete site specification](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2663) · [Continuous remainder](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L3449) · [Site free energy](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L3486) · [CPU event heat](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4136) · [CPU step](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4257) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-copies)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Discrete site specification](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2654) · [Remainder and free energy](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3404) · [CPU event heat](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4085) · [CPU step](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4212) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Corresponding device source, read only](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/kernels/discrete_jump.cuh#L1076) · [Site energy and inventory identities](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/discrete_jump.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-jumps)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

## Biological evidence

**Open.** Record receptor modification counts and the free-energy change in the same preparation, including methyl donor and product inventories.

Toews and Adler paired a fall in receptor-bound tracer with increased volatile product. Different assay denominators prevent a per-event balance.

**Unit** pJ per event with paired chemical amounts

### toews1979_methanol@1

After α-methylaspartate withdrawal, receptor tracer fell by 30 ± 8% of a separate reference and volatile tracer rose by 152 ± 41 cpm per 100 µL of capture solution. Table II, withdrawal of alpha-methylaspartate. [Toews and Adler (1979)](https://doi.org/10.1016/S0021-9258(17)37715-3)

- **Evidence role** descriptive

Two experiments. The spreads describe the deviation of each experiment from the mean.

The pooled release signal is consistent with demethylation. It supplies neither a complete molecule count nor an independent energy measurement. [Dataset manifest](../checks/data/receptor_modification.json) · [Comparison verdict](../PROGRESS.md#d564-receptors)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

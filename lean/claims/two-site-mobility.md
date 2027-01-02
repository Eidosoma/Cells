<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Two spherical sites dissipate positive power under a nonzero force pair

The translational Rotne–Prager–Yamakawa mobility for two sites has positive power at every positive separation. For any positive-definite mobility M, the resistance obtained by projecting its inverse through J is positive semidefinite. Generalized power equals site power with the same copy factor. It vanishes exactly for motions in the kernel of J.

## Assumptions

- Order the radii a ≥ b > 0 and take positive viscosity η. Resolve the translational forces into one longitudinal and two transverse components. Remove the common factor 1/(6πη) before comparing cross terms with 1/a and 1/b.
- The local inequalities cover separation outside contact, partial overlap and full inclusion for distinct centers. They do not establish positive definiteness of a general many-site assembly.
- For the projection assume a real, symmetric positive-definite M. The copy factor is positive. J maps generalized velocities into site velocities. Injectivity gives strictly positive projected resistance. The CPU reader uses one copy, SI units and translational sites without spin.

## Lean proof

**Proved**

- [CellsProofs.Transport.PairMobility.separate](../CellsProofs/Transport/PairMobility.lean#L18)
- [CellsProofs.Transport.PairMobility.overlap](../CellsProofs/Transport/PairMobility.lean#L36)
- [CellsProofs.Transport.PairMobility.included](../CellsProofs/Transport/PairMobility.lean#L60)
- [CellsProofs.Transport.PairMobility.mode_power](../CellsProofs/Transport/PairMobility.lean#L67)
- [CellsProofs.Transport.PairMobility.pair_power](../CellsProofs/Transport/PairMobility.lean#L83)
- [CellsProofs.Transport.PairMobility.project](../CellsProofs/Transport/PairMobility.lean#L108)
- [CellsProofs.Transport.PairMobility.independent](../CellsProofs/Transport/PairMobility.lean#L112)
- [CellsProofs.Transport.PairMobility.power](../CellsProofs/Transport/PairMobility.lean#L119)

Proof sources [Local two-site coefficient bounds and power decomposition](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Transport/PairMobility.lean) · [Imported Mathlib Matrix.PosDef.inv for the inverse solve](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L487) · [Imported Mathlib positive semidefinite congruence for any J](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L69) · [Imported Mathlib positive definite congruence for injective J](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L438)

## Numerical comparison

**Checked.** All 36 CPU cases passed on [D607](../PROGRESS.md#d607-mobility) and [D614](../PROGRESS.md#d614-mobility) for nine geometries in two orientations and both site orders. Independent scalar inverses gave matrix and force discrepancies below 3.46 × 10⁻¹⁵ relative to the largest reference entry. Site and generalized power agreed within 1.85 × 10⁻¹⁶ relative. The limit was 2 × 10⁻¹³. Coincident centers were refused. These checks cover the dense CPU solver only.

**Engine**

[Translational coupling by separation](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/rpy_mobility.py#L778-L904) · [CPU Cholesky solve and resistance projection](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/rpy_mobility.py#L1061-L1100) · [Column residuals and resistance certification](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/rpy_mobility.py#L369-L541) · [Two-site power and projection through a Jacobian](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/CellsProofs/Transport/PairMobility.lean) · [D614 CPU commands and interpretation](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/docs/CPU_REPLAYS.md#d614) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/pair_mobility.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/PROGRESS.md#d614-mobility)

[Tested engine d040b9ea7e9e](https://github.com/Eidosoma/Cells/commit/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) · [Evidence checkpoint 1e874615736e](https://github.com/Eidosoma/Cells/commit/1e874615736eca076885d3bec18e0b8317ea86c3)

**Engine**

[Dense translational coupling regimes](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/rpy_mobility.py#L559-L685) · [CPU assembly, Cholesky solve and projected resistance](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/rpy_mobility.py#L840-L879) · [Solution certification](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/rpy_mobility.py#L342-L389) · [Two-site power and projection through a Jacobian](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Transport/PairMobility.lean) · [D607 commands and interpretation](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/docs/CPU_REPLAYS.md#d607) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/pair_mobility.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/PROGRESS.md#d607-mobility)

[Tested engine dd6ebaa24ae2](https://github.com/Eidosoma/Cells/commit/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) · [Evidence checkpoint cbf5594b521d](https://github.com/Eidosoma/Cells/commit/cbf5594b521ddb9821a19d00ad36101ca4740988)

## Biological evidence

**Open.** Measure forces and simultaneous velocities of a pair of spherical probes at known viscosity, separation and radii along and across their line of centers.

**Unit** N, m/s, Pa s and m

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

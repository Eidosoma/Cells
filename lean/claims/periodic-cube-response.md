<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Symmetry and memory of periodic cube contacts

Each retained sine and cosine pair depends only on displacement. The finite three-dimensional response is symmetric and invariant under a common translation or integer phase wraps. For lag m ≥ 2, an impulse contributes the input and output averaging factors times decay raised to m−1.

## Assumptions

- Source and reader use equal real form factors on each axis. Each matched sine and cosine group has one modal weight, including the common decay.
- The timestep and diffusivity give a nonnegative modal exponent. At zero, the averaging factor is one. The first two lags have a separate short-range calculation.
- The proof concerns retained modes. No bound on omitted modes or numerical quadrature is assumed.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PeriodicContact.difference](../CellsProofs/Tissue/PeriodicContact.lean#L22)
- [CellsProofs.Tissue.PeriodicContact.translate](../CellsProofs/Tissue/PeriodicContact.lean#L26)
- [CellsProofs.Tissue.PeriodicContact.symmetric](../CellsProofs/Tissue/PeriodicContact.lean#L37)
- [CellsProofs.Tissue.PeriodicContact.shift_kernel](../CellsProofs/Tissue/PeriodicContact.lean#L45)
- [CellsProofs.Tissue.PeriodicContact.weights](../CellsProofs/Tissue/PeriodicContact.lean#L56)
- [CellsProofs.Tissue.PeriodicContact.recent_only](../CellsProofs/Tissue/PeriodicContact.lean#L75)
- [CellsProofs.Tissue.PeriodicContact.delay](../CellsProofs/Tissue/PeriodicContact.lean#L78)
- [CellsProofs.Tissue.PeriodicContact.readout](../CellsProofs/Tissue/PeriodicContact.lean#L88)

Proof sources [Imported Mathlib Real.cos_sub to contract each sine and cosine pair](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L560) · [Imported Mathlib Real.cos_add_int_mul_two_pi for periodicity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Basic.lean#L345) · [Imported Mathlib Real.add_one_le_exp for the averaging bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L641) · [Local delayed-mode recurrence](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L68)

## Numerical comparison

**Open.** Use checks/periodic_cube.py on the periodic contact interface. It compares moving offers with independent truncated-normal moments and a sum over grouped harmonics, including translations across the boundary.

## Biological evidence

**Open.** Measure the concentration averaged over a moving contact after a known localized change, with positions, diffusivity and boundary conditions recorded independently.

**Unit** µM, µm and s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

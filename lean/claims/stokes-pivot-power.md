<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Force-free motion and power at a swimmer pivot

Eliminating a free body velocity minimizes the resistance quadratic. Under the pivot equations, shaft power splits into nonnegative viscous and hinge losses plus signed elastic storage. The direct relaxation and the averaged midpoint rule each have an exact storage identity.

## Assumptions

- Use the same positive definite resistance for the reduced shaft block and the body map. The scalar completion of the square applies per eliminated direction. The general matrix reduction uses the shaft resistance result.
- Work in one frame. Resolve the transverse equations componentwise with nonnegative drags, stiffness and weights. A direct compliant step holds the spring target fixed. The averaged hinge uses the midpoint shape.
- Supply a solution of the force and hinge equations, including zero shear in the rigid case. The power identities do not establish solver convergence or compatibility of arbitrary supplied tables.

## Lean proof

**Proved**

- [CellsProofs.Transport.StokesPivot.force_free](../CellsProofs/Transport/StokesPivot.lean#L17)
- [CellsProofs.Transport.StokesPivot.direct_power](../CellsProofs/Transport/StokesPivot.lean#L24)
- [CellsProofs.Transport.StokesPivot.viscous_nonneg](../CellsProofs/Transport/StokesPivot.lean#L29)
- [CellsProofs.Transport.StokesPivot.direct_travel](../CellsProofs/Transport/StokesPivot.lean#L33)
- [CellsProofs.Transport.StokesPivot.averaged_power](../CellsProofs/Transport/StokesPivot.lean#L49)
- [CellsProofs.Transport.StokesPivot.slip](../CellsProofs/Transport/StokesPivot.lean#L58)
- [CellsProofs.Transport.StokesPivot.averaged_nonneg](../CellsProofs/Transport/StokesPivot.lean#L60)
- [CellsProofs.Transport.StokesPivot.midpoint_storage](../CellsProofs/Transport/StokesPivot.lean#L64)

Proof sources [Imported Mathlib Real.exp_add for the relaxation energy](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L199) · [Imported Mathlib Real.exp_le_one_iff for nonnegative dissipation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L331)

Uses [Eliminating a force-free body preserves positive shaft resistance and power](force-free-shaft-resistance.md)

## Numerical comparison

**Checked.** All 256 CPU solves passed for five shafts, 32 masks, two drives and both coupling modes with rigid or compliant hinges. Full-matrix body residuals stayed below 5.56 × 10⁻¹⁶ in scaled units. The flux, power and step residuals stayed below 1.43 × 10⁻¹⁴ s⁻¹, 2.55 × 10⁻²¹ pJ/s and 5.17 × 10⁻²⁶ pJ.

**Engine**

[Assembly and mask selection](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L1626) · [Stokes pivot solve](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L1760) · [Power check](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2149) · [Rotation coefficients](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2189) · [Frame and position update](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2257) · [Pivot identities and rigid motion](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/StokesPivot.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/stokes_pivot.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-pivot)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Assembly and mask selection](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L1625) · [Stokes pivot solve](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L1759) · [Power check](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2148) · [Rotation coefficients](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2188) · [Frame and position update](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2256) · [Corresponding device source, read only](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/kernels/hydro_5x5.cuh#L225) · [Pivot identities and rigid motion](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/CellsProofs/Transport/StokesPivot.lean) · [Swimming observations](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/data/motor_switch_swimming.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/stokes_pivot.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/PROGRESS.md#d564-pivot)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 9693e68fb05d](https://github.com/Eidosoma/Cells/commit/9693e68fb05d36e4fd1a76568948b5e9fad9ad83)

## Biological evidence

**Open.** Pair signed body and bundle velocities with the same swimmer’s translation, independently calibrated resistance and pivot load.

- [A force-free reduction predicts the joint motion and mechanical power of a freely swimming cell from its shaft rates.](../WET_LAB_EVIDENCE.md#pair-swimmer-body-bundle) · Comparison unresolved

One study pairs translation and rotation by cell. The other gives population measurements. The force-free power prediction remains untested.

**Unit** Hz, µm/s and pJ/s

### darnton2007_free_swimming@1

In motility buffer the same cells yielded mean body and bundle rotation magnitudes of 23 and 131 Hz and speed 29 µm/s. With methylcellulose the means were 21 and 67 Hz and 31 µm/s. Figs. 1–2, Table 2 and Figs. 8–9. [Darnton et al. (2007)](https://doi.org/10.1128/JB.01501-06)

- **Evidence role** descriptive

Table 2, 32 cells per medium. SD in the same order was 8 Hz, 31 Hz and 6 µm/s in buffer, then 11 Hz, 24 Hz and 10 µm/s.

The rotation magnitudes come from wobble and bundle phase. Body sign uses torque balance. The relative motor frequency is derived, as are thrust and drag from assumed geometries. [Dataset manifest](../checks/data/motor_switch_swimming.json) · [Comparison verdict](../PROGRESS.md#d564-motor-data)

### lisevich2025_ensemble_rotation@1

Body and flagellar rotation spectra imply a relative motor frequency near 220 Hz. Translation came from separate movies across flagellar expression conditions. Fig. 2d–e, Supplementary Fig. 2 and Methods. [Lisevich et al. (2025)](https://doi.org/10.1038/s41467-025-56980-x)

- **Evidence role** descriptive

Approximate population value. No per-cell covariance with translation or measured torque is available from this comparison.

The derived frequency also enters the model. Separate population readouts cannot establish the joint per-cell velocity map or dissipation. [Dataset manifest](../checks/data/motor_switch_swimming.json) · [Comparison verdict](../PROGRESS.md#d564-motor-data)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)

import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.GroupWithZero.Finset
import Mathlib.Data.Real.Basic

/-! # Cellular volume assigned to a uniform grid

The assigned volume is used to check the dilute limit. The exterior water
volume of each voxel stays fixed. Inactive cells have zero assigned volume.
-/

namespace CellsProofs.Tissue.VoxelVolumeFraction

variable {C V : Type*} [Fintype C] [Fintype V]

/-- Each cell divides its volume among its ports and their stencils.
The combined shares sum to one, even when several ports reach one voxel. -/
theorem assigned_total (volume : C → ℝ) (share : C → V → ℝ)
    (normalized : ∀ i, ∑ j, share i j = 1) :
    (∑ j, ∑ i, share i j * volume i) = ∑ i, volume i := by
  rw [Finset.sum_comm]
  simp_rw [← Finset.sum_mul, normalized, one_mul]

variable [Nonempty V]

/-- A common positive voxel volume allows a single division after reduction. -/
theorem peak_fraction (assigned : V → ℝ) {voxel : ℝ} (positive : 0 < voxel) :
    (Finset.univ.sup' Finset.univ_nonempty fun j => assigned j / voxel) =
      Finset.univ.sup' Finset.univ_nonempty assigned / voxel :=
  (Finset.sup'_div₀ positive assigned Finset.univ Finset.univ_nonempty).symm

/-- The non-strict cap admits equality and excludes every local overflow. -/
theorem admit_iff (assigned : V → ℝ) {voxel : ℝ} (positive : 0 < voxel) (cap : ℝ) :
    Finset.univ.sup' Finset.univ_nonempty assigned / voxel ≤ cap ↔
      ∀ j, assigned j ≤ cap * voxel := by
  rw [div_le_iff₀ positive, Finset.sup'_le_iff]
  simp

end CellsProofs.Tissue.VoxelVolumeFraction

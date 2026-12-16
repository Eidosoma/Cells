import CellsProofs.Tissue.VoxelVolumeFraction
import CellsProofs.Chemistry.TurnoverVolume
import Mathlib.Data.Complex.Exponential
import Mathlib.Tactic.Linarith

/-! # Observations at a moving footprint, inside the cell and across two voxels -/

namespace CellsProofs.Tissue.FieldObservations

variable {V : Type*} [Fintype V]

/-- V ranges only over the eligible voxels of the footprint. A common shift
covers both subtracting a row maximum and moving along a one-layer axis. -/
theorem shifted_weight (x : V → ℝ) (d : ℝ) (j : V) :
    Real.exp (x j + d) / (∑ i, Real.exp (x i + d)) =
    Real.exp (x j) / (∑ i, Real.exp (x i)) := by
  simp_rw [Real.exp_add]
  rw [← Finset.sum_mul, mul_div_mul_right _ _ (Real.exp_pos d).ne']

variable [Nonempty V]

theorem positive_weight (x : V → ℝ) (j : V) :
    0 < Real.exp (x j) / (∑ i, Real.exp (x i)) :=
  div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)

/-- Restaging a fixed-volume cell can invalidate the bound even though
total assigned volume is conserved. It must hold at every new footprint. -/
theorem moving_cap {T : Type*} (assigned : T → V → ℝ) {voxel : ℝ}
    (hv : 0 < voxel) (cap : ℝ) :
    (∀ t, Finset.univ.sup' Finset.univ_nonempty (assigned t) / voxel ≤ cap) ↔
    ∀ t i, assigned t i ≤ cap * voxel :=
  forall_congr' fun t => VoxelVolumeFraction.admit_iff (assigned t) hv cap

theorem eight_to_one {v voxel cap : ℝ} (hv : 0 < voxel)
    (start : v ≤ 8 * (cap * voxel)) (finish : cap * voxel < v) :
    (v / 8) / voxel ≤ cap ∧ cap < v / voxel := by
  rw [div_le_iff₀ hv, lt_div_iff₀ hv]
  exact ⟨by linarith, finish⟩

omit [Fintype V] [Nonempty V] in
/-- Reordering the ports and their weights together preserves every assigned volume. -/
theorem reindex_shares {P Q : Type*} [Fintype P] [Fintype Q] (e : Q ≃ P)
    (volume : P → ℝ) (share : P → V → ℝ) :
    (fun j => ∑ i, volume (e i) * share (e i) j) =
    (fun j => ∑ i, volume i * share i j) :=
  funext fun j => e.sum_comp (fun i => volume i * share i j)

/-- Apply the inclusive local limit to either declaration order. -/
theorem reindex_cap {P Q : Type*} [Fintype P] [Fintype Q] (e : Q ≃ P)
    (volume : P → ℝ) (share : P → V → ℝ) {voxel : ℝ} (hv : 0 < voxel) (cap : ℝ) :
    Finset.univ.sup' Finset.univ_nonempty
      (fun j => ∑ i, volume (e i) * share (e i) j) / voxel ≤ cap ↔
    ∀ j, (∑ i, volume i * share i j) ≤ cap * voxel := by
  rw [reindex_shares, VoxelVolumeFraction.admit_iff _ hv]

/-- A stored concentration is faithful precisely when its current-volume
inventory is the measured amount. The old volume gives a signed bias. -/
theorem readback {v : ℝ} (hv : 0 < v) (stored amount : ℝ) :
    stored = amount / v ↔ stored * v = amount := eq_div_iff hv.ne'

theorem stale_bias (n : ℝ) {v₀ v₁ : ℝ} (h₀ : 0 < v₀) (h₁ : 0 < v₁) :
    n / v₀ - n / v₁ = n * (v₁ - v₀) / (v₀ * v₁) := by
  field_simp
  ring

/-- A supplied reference can be subtracted directly. An exact detour
through the mean is equivalent, but loss of the small term is detectable. -/
theorem explicit_baseline (x mean base : ℝ) {vol : ℝ} (hv : 0 < vol) :
    ((x - mean) + (mean - base)) * vol = (x - base) * vol ∧
    ((x - base) * vol + base * vol) / vol = x := by
  constructor
  · ring
  · rw [← add_mul, sub_add_cancel, mul_div_cancel_right₀ _ hv.ne']

/-- A reflecting two-voxel Crank–Nicolson sweep. For a total of two
forms with the same diffusivity the form fluxes add to this same rule. -/
def Sweep (r a b u v : ℝ) : Prop :=
  u = a + r * ((b - a) + (v - u)) ∧ v = b + r * ((a - b) + (u - v))

theorem add_sweeps {r a b u v c d x y : ℝ} (s : Sweep r a b u v) (t : Sweep r c d x y) :
    Sweep r (a + c) (b + d) (u + x) (v + y) := by
  rcases s with ⟨s₁, s₂⟩
  rcases t with ⟨t₁, t₂⟩
  constructor <;> linarith

theorem sweep_mode {r a b u v : ℝ} (hr : 0 ≤ r) (s : Sweep r a b u v) :
    u + v = a + b ∧ u - v = (a - b) * ((1 - 2 * r) / (1 + 2 * r)) := by
  rcases s with ⟨l, h⟩
  constructor
  · linarith
  · rw [← mul_div_assoc, eq_div_iff (by positivity : 1 + 2 * r ≠ 0)]
    linarith

theorem two_sweeps {r a b u v x y : ℝ} (hr : 0 ≤ r)
    (first : Sweep r a b u v) (second : Sweep r u v x y) :
    x + y = a + b ∧ x - y = (a - b) * ((1 - 2 * r) / (1 + 2 * r)) ^ 2 := by
  obtain ⟨h₁, d₁⟩ := sweep_mode hr first
  obtain ⟨h₂, d₂⟩ := sweep_mode hr second
  exact ⟨h₂.trans h₁, by rw [d₂, d₁, mul_assoc, sq]⟩

end CellsProofs.Tissue.FieldObservations

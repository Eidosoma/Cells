import CellsProofs.Tissue.OverlappingFieldExchange

/-! # Physical contact volumes in an overlapping field (D540)

Each row w contains the fractions of one box in distinct voxels. The positive
ratio ρ is the box volume divided by the common voxel volume. Geometry and
boundary wrapping supply w. The argument starts after duplicate slots merge.
-/

namespace CellsProofs.Tissue.BoxContact

open CellsProofs.Tissue.ContinuumFieldExchange (mean secretion_stage)
open CellsProofs.Tissue.OverlappingFieldExchange

noncomputable section

/-- The stored binary64 centre 1 μm times a reciprocal spacing of 500000
lies just below 1/2. Subtracting 1/2 before rounding the product selects a
different starting index. This example only compares the two exact inputs to floor. -/
theorem lower_face_floor :
    let x : ℝ := 4722366482869645 / 2 ^ 72
    x * 500000 - 1 / 2 = -3339 / 2 ^ 67 ∧
    ⌊x * 500000 - 1 / 2⌋ = -1 ∧ ⌊(1 : ℝ) / 2 - 1 / 2⌋ = 0 := by
  norm_num [Int.floor_eq_iff]

variable {P V : Type*} [Fintype P]
variable (w : P → V → ℝ) (ρ : P → ℝ)

/-- Requested fraction of voxel v before competition. -/
def demand (p : P) (v : V) : ℝ := ρ p * w p v

/-- If the total intersection volume in a voxel fits, boxes may share its
index without competing. Intersections include all periodic images. -/
theorem load_of_intersections (v : V) {vol : ℝ} (hv : 0 < vol)
    (contact overlap : P → ℝ) (hc : ∀ p, 0 < contact p)
    (hr : ∀ p, ρ p = contact p / vol) (hw : ∀ p, w p v = overlap p / contact p)
    (hfit : ∑ p, overlap p ≤ vol) : load (demand w ρ) v ≤ 1 := by
  calc
    _ = ∑ p, overlap p / vol := by
      apply Finset.sum_congr rfl
      intro p _
      rw [demand, hr, hw]
      field_simp [(hc p).ne', hv.ne']
      ring
    _ ≤ 1 := by rw [← Finset.sum_div, div_le_iff₀ hv, one_mul]; exact hfit

variable [Fintype V] [Nonempty V]

/-- Allocated volume in units of a single voxel, equal to σ times ρ. -/
def scale (p : P) : ℝ := ρ p / divisor (demand w ρ) p

theorem scale_pos (p : P) (hr : 0 < ρ p) : 0 < scale w ρ p :=
  div_pos hr (zero_lt_one.trans_le (one_le_divisor _ _))

/-- A voxel can supply at most its own volume, even to boxes of unequal sizes. -/
theorem capacity (v : V) (hw : ∀ p i, 0 ≤ w p i) (hr : ∀ p, 0 < ρ p) :
    (∑ p, share (demand w ρ) p v) ≤ 1 :=
  (allocated_le (w := demand w ρ) (fun p i => mul_nonneg (hr p).le (hw p i)) v).trans
    (min_le_left _ _)

theorem staged_amount (p : P) (x : V → ℝ) :
    mean (share (demand w ρ) p) x = scale w ρ p * mean (w p) x := by
  unfold mean share scale demand
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun v _ => by ring

theorem allocated_volume (p : P) (vol : ℝ) (hrow : ∑ v, w p v = 1) :
    mean (share (demand w ρ) p) (fun _ => vol) = scale w ρ p * vol := by
  rw [staged_amount]
  simp only [mean, ← Finset.sum_mul, hrow, one_mul]

/-- Competition rescales stock and volume together, preserving the sampled concentration. -/
theorem concentration (p : P) (x : V → ℝ) (vol : ℝ) (hr : 0 < ρ p) :
    mean (share (demand w ρ) p) x / (scale w ρ p * vol) = mean (w p) x / vol := by
  rw [staged_amount, mul_div_mul_left _ _ (scale_pos w ρ p hr).ne']

/-- On any mesh with no overload at this port, a uniform field supplies C times
the declared physical contact volume. -/
theorem uniform_contact (p : P) {vol : ℝ} (hv : 0 < vol) (contact c : ℝ)
    (hr : ρ p = contact / vol) (hrow : ∑ v, w p v = 1)
    (hload : ∀ v, 0 < demand w ρ p v → load (demand w ρ) v ≤ 1) :
    mean (share (demand w ρ) p) (fun _ => c * vol) = c * contact := by
  rw [allocated_volume w ρ p _ hrow, scale, divisor_eq_one_of_no_overload _ _ hload, hr, div_one]
  field_simp [hv.ne']
  ring

/-- Uniform addition to the allocated volume credits each voxel by its original
geometric weight times the amount secreted, even under competition. -/
theorem secretion_credit (p : P) (v : V) (m : ℝ) (hr : 0 < ρ p) :
    share (demand w ρ) p v * (m * (scale w ρ p)⁻¹) = w p v * m := by
  have hd := (zero_lt_one.trans_le (one_le_divisor (demand w ρ) p)).ne'
  unfold share scale
  rw [show demand w ρ p v = ρ p * w p v from rfl]
  field_simp [hd, hr.ne']
  ring

/-- Endpoint concentrations are expressed as amounts per whole voxel. -/
def finalStock (x : V → ℝ) (a b : P → ℝ) (v : V) : ℝ :=
  returned (x v) (fun p => share (demand w ρ) p v)
    (fun p => endpointStock (x v) (a p) (b p) (scale w ρ p)⁻¹)

theorem finalStock_pos (x : V → ℝ) (a b : P → ℝ) (v : V)
    (hw : ∀ p i, 0 ≤ w p i) (hr : ∀ p, 0 < ρ p)
    (hx : 0 < x v) (ha : ∀ p, 0 < a p) (hb : ∀ p, 0 < b p) :
    0 < finalStock w ρ x a b v :=
  shared_voxel_pos (demand w ρ) v (fun p i => mul_nonneg (hr p).le (hw p i)) hx
    (fun p => endpointStock_pos hx (ha p) (hb p) (inv_pos.mpr (scale_pos w ρ p (hr p))))

/-- Simultaneous uptake and secretion change the grid by exactly the sum of
the changes in all the ports, with no common port volume required. -/
theorem exchange_conserves (x : V → ℝ) (a b : P → ℝ)
    (hrow : ∀ p, ∑ v, w p v = 1) (hr : ∀ p, 0 < ρ p)
    (hin : ∀ p, mean (share (demand w ρ) p) x = a p) (ha : ∀ p, 0 < a p) :
    (∑ v, (finalStock w ρ x a b v - x v)) = ∑ p, (b p - a p) := by
  apply material_balance x (share (demand w ρ))
    (fun p v => endpointStock (x v) (a p) (b p) (scale w ρ p)⁻¹) a b hin
  intro p
  by_cases h : b p ≤ a p
  · simp only [endpointStock, if_pos h]
    exact uptake_endpoint _ _ _ (ha p) (hin p)
  · simp only [endpointStock, if_neg h]
    rw [staged_amount, secretion_stage _ _ _ (hrow p), mul_add,
      ← staged_amount, hin p, mul_left_comm (scale w ρ p), mul_inv_cancel₀ (scale_pos w ρ p (hr p)).ne']
    ring

end

end CellsProofs.Tissue.BoxContact

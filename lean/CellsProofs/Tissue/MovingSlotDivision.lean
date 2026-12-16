import CellsProofs.Tissue.DivisionBridge
import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.Floor.Semiring

/-! # Division into an existing slot and a newly active slot

Fractions for volume, membrane area and the number of rotors may differ.
The state of an inactive template is excluded from the live inventory.
-/

namespace CellsProofs.Tissue.MovingSlotDivision

open DivisionBridge

/-- Each output uses its own reference. This includes a zero target
in a dormant slot whose declared fixed charge is nonzero. -/
theorem charge_anchors (q f ref₁ ref₂ : ℝ) :
    ref₁ + (f * q - ref₁) = f * q ∧
    ref₂ + ((q - f * q) - ref₂) = (1 - f) * q := by
  constructor <;> ring

/-- The proportional baseline includes the immobile background and all species.
Only the compensating carriers are indexed by I. -/
theorem cell_charges {I : Type*} [Fintype I] (w z : I → ℝ) {F : ℝ}
    (hF : F ≠ 0) (hz : ∀ i, z i ≠ 0) (hw : ∑ i, w i = 1) (q f a : ℝ) :
    let dq := ∑ i, z i * F * (w i * ((a - f) * q) / (z i * F))
    f * q + dq = a * q ∧ (1 - f) * q - dq = (1 - a) * q := by
  dsimp only
  rw [carrier_charge w z _ hF hz hw]
  constructor <;> ring

/-- The original outside plate has charge −q and the inactive one has zero
net charge. A signed counter-ion transfer closes each pair separately. -/
theorem exterior_plates {z F : ℝ} (hz : z ≠ 0) (hF : F ≠ 0) (q a : ℝ) :
    let dn := -((1 - a) * q) / (z * F)
    a * q + (-q - z * F * dn) = 0 ∧ (1 - a) * q + z * F * dn = 0 := by
  dsimp only
  rw [mul_div_cancel₀ _ (mul_ne_zero hz hF)]
  constructor <;> ring

/-- With charge and capacitance partitioned by the same area fraction,
the two daughter voltages agree and the capacitor energies add. -/
theorem electrical_split {a c : ℝ} (ha : 0 < a) (hb : a < 1) (hc : 0 < c)
    (v : ℝ) :
    let v₁ := a * (c * v) / (a * c)
    let v₂ := (1 - a) * (c * v) / ((1 - a) * c)
    v₁ = v ∧ v₂ = v ∧
    a * c * v₁ ^ 2 / 2 + (1 - a) * c * v₂ ^ 2 / 2 = c * v ^ 2 / 2 := by
  dsimp only
  rw [patch_voltage v ha hc, patch_voltage v (sub_pos.mpr hb) hc]
  exact ⟨rfl, rfl, by ring⟩

/-- The intracellular contribution of a species to the split work divided by RT.
The signed work of moving exterior counter-ions is accounted for separately. -/
theorem unmixing {n f : ℝ} (hn : 0 < n) (hf : 0 < f) (hg : f < 1)
    (d : ℝ) (h₁ : 0 < f * n + d) (h₂ : 0 < (1 - f) * n - d) :
    let b := f * n
    let c := (1 - f) * n
    (b + d) + (c - d) = n ∧
    0 ≤ (b + d) * Real.log ((b + d) / b) + (c - d) * Real.log ((c - d) / c) := by
  exact ⟨species_balance n f d, unmixing_nonneg h₁ h₂ (mul_pos hf hn)
    (mul_pos (sub_pos.mpr hg) hn) (by ring)⟩

/-- Integer allocation uses the quota before flooring. Each live daughter
has at least one rotor precisely on the half-open interval [1,N). -/
theorem rotor_allocation (n : ℕ) {r : ℝ} (hr : 0 ≤ r) (hs : r ≤ 1) :
    let x := r * n
    let k := ⌊x⌋₊
    k + (n - k) = n ∧ (0 < k ∧ 0 < n - k ↔ 1 ≤ x ∧ x < n) := by
  have hx : 0 ≤ r * (n : ℝ) := mul_nonneg hr (by positivity)
  have hk : ⌊r * (n : ℝ)⌋₊ ≤ n :=
    Nat.floor_le_of_le (mul_le_of_le_one_left (by positivity) hs)
  dsimp only
  refine ⟨Nat.add_sub_of_le hk, ?_⟩
  have lo : 0 < ⌊r * (n : ℝ)⌋₊ ↔ 1 ≤ r * (n : ℝ) := by
    simpa only [not_lt] using (Nat.floor_lt_one hx).not
  rw [lo, tsub_pos_iff_lt, Nat.floor_lt hx]

/-- A positive shift before flooring can move one rotor between slots while
conserving the total. The lower and upper bounds specify both adjacent bins. -/
theorem shifted_quota {x eps : ℝ} (k : ℕ) (hx : (k : ℝ) ≤ x) (hu : x < k + 1)
    (lo : (k : ℝ) + 1 ≤ x + eps) (hi : x + eps < (k : ℝ) + 2) :
    ⌊x⌋₊ = k ∧ ⌊x + eps⌋₊ = k + 1 := by
  have hk : 0 ≤ (k : ℝ) := by positivity
  refine ⟨(Nat.floor_eq_iff (hk.trans hx)).2 ⟨hx, hu⟩, ?_⟩
  apply (Nat.floor_eq_iff (by linarith : 0 ≤ x + eps)).2
  push_cast
  constructor <;> linarith

/-- A binary64 input immediately below one half, viewed as an exact real.
The gap to the cut is already present before adding the shift. -/
theorem four_rotors :
    let r : ℝ := 1 / 2 - 1 / 2 ^ 54
    ⌊4 * r⌋₊ = 1 ∧ ⌊4 * r + 1 / 10 ^ 12⌋₊ = 2 := by
  dsimp only
  apply shifted_quota 1 <;> norm_num

end CellsProofs.Tissue.MovingSlotDivision

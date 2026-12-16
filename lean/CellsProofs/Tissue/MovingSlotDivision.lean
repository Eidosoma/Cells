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

/-- Suppose the rounded product p is at least as close to x as any integer in
the allocation range. This holds when x is rounded to nearest and those integers
are representable. The error e need only have the right sign at integer p. -/
theorem floor_from_product {n : ℕ} {x p e : ℝ} (hx : 0 ≤ x) (hxn : x ≤ n)
    (hpn : p ≤ n) (hnear : ∀ i : ℕ, i ≤ n → |x - p| ≤ |x - (i : ℝ)|)
    (herr : p = (⌊p⌋₊ : ℝ) → (e < 0 ↔ x < p)) :
    ⌊x⌋₊ = if p = (⌊p⌋₊ : ℝ) ∧ e < 0 then ⌊p⌋₊ - 1 else ⌊p⌋₊ := by
  let k := ⌊x⌋₊
  have lo : (k : ℝ) ≤ x := Nat.floor_le hx
  have hi : x < (k : ℝ) + 1 := Nat.lt_floor_add_one x
  have left : (k : ℝ) ≤ p := by
    have h := hnear k (Nat.floor_le_of_le hxn)
    rw [abs_of_nonneg (sub_nonneg.mpr lo)] at h
    linarith [le_abs_self (x - p)]
  have right : p ≤ (k : ℝ) + 1 := by
    by_cases h : k + 1 ≤ n
    · have near := hnear (k + 1) h
      push_cast at near
      rw [abs_of_nonpos (sub_nonpos.mpr hi.le)] at near
      linarith [neg_le_abs (x - p)]
    · have hn : n ≤ k + 1 := le_of_not_ge h
      exact hpn.trans (by exact_mod_cast hn)
  have hp := (Nat.cast_nonneg k).trans left
  rcases right.eq_or_lt with edge | inner
  · have hk : ⌊p⌋₊ = k + 1 := by
      apply (Nat.floor_eq_iff hp).mpr
      push_cast
      constructor <;> linarith
    have he : p = (⌊p⌋₊ : ℝ) := by rw [hk, Nat.cast_add, Nat.cast_one, edge]
    rw [if_pos ⟨he, (herr he).mpr (by linarith)⟩, hk, Nat.add_sub_cancel]
  · have hk : ⌊p⌋₊ = k := (Nat.floor_eq_iff hp).mpr ⟨left, inner⟩
    have keep : ¬(p = (⌊p⌋₊ : ℝ) ∧ e < 0) := by
      rintro ⟨he, he'⟩
      have lt := (herr he).mp he'
      rw [hk] at he
      linarith
    rw [if_neg keep, hk]

/-- Three times the binary64 approximation from below to one third is
exactly the midpoint between one and its predecessor. -/
theorem three_rotors :
    let r : ℝ := 6004799503160661 / 2 ^ 54
    3 * r = 1 - 1 / 2 ^ 54 ∧ ⌊3 * r⌋₊ = 0 ∧ ⌊(1 : ℝ)⌋₊ = 1 := by
  norm_num

end CellsProofs.Tissue.MovingSlotDivision

import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Topology.Order.IntermediateValue

/-! # Discrete site transfers and continuous remainders (D562, Hook C)

q is µM per copy. The positive physical scale is 0.001 times gibbs_scale.
Here the source starts with n+1 copies, so subtraction is never truncated.
The pair excludes any cofactors and external work, which have separate entries.
-/

namespace CellsProofs.Chemistry.DiscreteJump
noncomputable section

def rem (q x : ℝ) (n : ℕ) : ℝ := x - n * q

/-- Both the integer and the total concentration inventories close. -/
theorem site_balance (n k : ℕ) (q x y : ℝ) :
    (n + 1) + k = n + (k + 1) ∧ (x - q) + (y + q) = x + y := by
  exact ⟨by omega, by ring⟩

/-- The discrete event alone cannot alter either continuous pool. -/
theorem unchanged (n k : ℕ) (q x y : ℝ) :
    rem q (x - q) n = rem q x (n + 1) ∧ rem q (y + q) (k + 1) = rem q y k := by
  unfold rem
  push_cast
  constructor <;> ring

/-- Free energy per site species including the exact count factorial. -/
def discrete (s q μ : ℝ) (n : ℕ) : ℝ :=
  s * q * (n * μ + n * Real.log q + Real.log (Nat.factorial n : ℝ))

def smooth (s μ y : ℝ) : ℝ := s * y * (μ + Real.log y - 1)

def site (s q μ x : ℝ) (n : ℕ) : ℝ :=
  discrete s q μ n + smooth s μ (rem q x n)

/-- One added copy costs the potential at the *new* count, including 0 → 1. -/
theorem one_copy (s μ : ℝ) {q : ℝ} (hq : 0 < q) (n : ℕ) :
    discrete s q μ (n + 1) - discrete s q μ n =
      s * q * (μ + Real.log (q * (n + 1 : ℝ))) := by
  have hn : (n : ℝ) + 1 ≠ 0 := by positivity
  have hf : (Nat.factorial n : ℝ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos n).ne'
  unfold discrete
  rw [Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one,
    Real.log_mul hn hf, Real.log_mul hq.ne' hn]
  ring

def jumpHeat (s q μ ν : ℝ) (n k : ℕ) : ℝ :=
  s * q * ((μ + Real.log (q * (n + 1 : ℝ))) - (ν + Real.log (q * (k + 1 : ℝ))))

/-- Signed heat of the source and destination. No sign test is assumed per random jump. -/
theorem event_balance (s μ ν x y : ℝ) {q : ℝ} (hq : 0 < q) (n k : ℕ) :
    site s q μ (x - q) n + site s q ν (y + q) (k + 1) + jumpHeat s q μ ν n k =
      site s q μ x (n + 1) + site s q ν y k := by
  obtain ⟨ha, hb⟩ := unchanged n k q x y
  unfold site jumpHeat
  rw [ha, hb, mul_sub, ← one_copy s μ hq n, ← one_copy s ν hq k]
  ring

/-- Swapping source and destination at the post-event counts cancels the heat. -/
theorem reverse_heat (s q μ ν : ℝ) (n k : ℕ) :
    jumpHeat s q μ ν n k + jumpHeat s q ν μ k n = 0 := by
  unfold jumpHeat
  ring

/-- The mean logarithm during a smooth displacement, with the zero-step limit. -/
def meanLog (a b : ℝ) : ℝ :=
  if b = a then Real.log a
  else (b * (Real.log b - 1) - a * (Real.log a - 1)) / (b - a)

/-- A smooth advance at fixed count books the secant of the remainder energy. -/
theorem smooth_balance (s q μ x y : ℝ) (n : ℕ) :
    site s q μ y n - s * (y - x) * (μ + meanLog (rem q x n) (rem q y n)) =
      site s q μ x n := by
  have hd : y - x = rem q y n - rem q x n := by unfold rem; ring
  rw [hd]
  unfold site meanLog smooth
  split
  · rename_i h
    rw [h]
    ring
  · rename_i h
    have hn := sub_ne_zero.mpr h
    field_simp
    ring

/-- Event and smooth contributions may be interleaved arbitrarily. Any other
energy stores and external work must be accounted for before applying this sum. -/
theorem path_balance (G H : ℕ → ℝ) (steps : ℕ)
    (step : ∀ i < steps, G (i+1) + H i = G i) :
    (∑ i ∈ Finset.range steps, H i) = G 0 - G steps := by
  rw [← Finset.sum_range_sub' G steps]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [← step i (Finset.mem_range.mp hi)]
  ring

/-- A mask selects any union of connected components of the site graph.
Each event changes its source by −1 and destination by +1. Continuous
evolution changes neither count. Summing this law also permits empty traces. -/
theorem component_balance {I : Type*} (mask : I → ℤ) (src dst : ℕ → I)
    (total : ℕ → ℤ) (steps : ℕ) (closed : ∀ i < steps, mask (src i) = mask (dst i))
    (event : ∀ i < steps, total (i+1) = total i - mask (src i) + mask (dst i)) :
    total steps = total 0 := by
  induction steps with
  | zero => rfl
  | succ n ih =>
    rw [event n (by omega), closed n (by omega), sub_add_cancel]
    exact ih (fun i hi => closed i (by omega)) (fun i hi => event i (by omega))

/-- Equal total concentrations hide a copy swap in the summed free energy,
even if the species have different standard potentials. -/
theorem invisible_swap (s q μ ν x : ℝ) (n k : ℕ) :
    site s q μ x n + site s q ν x k = site s q μ x k + site s q ν x n := by
  unfold site discrete smooth rem
  ring

private theorem collision_root :
    ∃ a : ℝ, 0 < a ∧ (a+1) * Real.log (a+1) - a * Real.log a = 1 := by
  let f := fun a : ℝ => (a+1) * Real.log (a+1) - a * Real.log a
  have low : f (1/4) < 1 := by
    have h := Real.log_le_sub_one_of_pos (by norm_num : (0:ℝ) < 1/4+1)
    have h2 := Real.log_le_sub_one_of_pos (by norm_num : (0:ℝ) < 2)
    have h4 : Real.log (1/4) = -(Real.log 2 + Real.log 2) := by
      rw [one_div, Real.log_inv, show (4:ℝ) = 2*2 by norm_num,
        Real.log_mul (by norm_num) (by norm_num)]
    unfold f
    rw [h4]
    linarith
  have high : 1 < f 1 := by
    have h := Real.log_lt_sub_one_of_pos (by norm_num : (0:ℝ) < 2⁻¹) (by norm_num)
    rw [Real.log_inv] at h
    norm_num [f] at h ⊢
    linarith
  have cont : ContinuousOn f (Set.Icc (1/4) 1) := by
    have pos (x : ℝ) (hx : x ∈ Set.Icc (1/4 : ℝ) 1) : 0 < x :=
      lt_of_lt_of_le (by norm_num) hx.1
    have h := continuousOn_id (s := Set.Icc (1/4 : ℝ) 1)
    have g := h.add (continuousOn_const (c := (1:ℝ)))
    exact (g.mul (g.log fun x hx => (add_pos (pos x hx) one_pos).ne')).sub
      (h.mul (h.log fun x hx => (pos x hx).ne'))
  obtain ⟨a, ha, e⟩ := intermediate_value_Ioo (by norm_num) cont
    (show (1:ℝ) ∈ Set.Ioo (f (1/4)) (f 1) from ⟨low, high⟩)
  exact ⟨a, lt_trans (by norm_num) ha.1, e⟩

/-- Even a single missing copy can pass a perfect energy check at fixed total
concentration. Both continuous pools are strictly positive. -/
theorem invisible_loss (s μ : ℝ) {q : ℝ} (hq : 0 < q) :
    ∃ x > q, site s q μ x 1 = site s q μ x 0 := by
  obtain ⟨a, ha, h⟩ := collision_root
  refine ⟨(a+1)*q, by nlinarith, ?_⟩
  unfold site
  rw [show rem q ((a+1)*q) 1 = a*q by simp [rem]; ring,
      show rem q ((a+1)*q) 0 = (a+1)*q by simp [rem]]
  unfold discrete smooth
  rw [Real.log_mul ha.ne' hq.ne', Real.log_mul (add_pos ha one_pos).ne' hq.ne']
  simp only [Nat.factorial_one, Nat.factorial_zero, Nat.cast_one, Nat.cast_zero, Real.log_one]
  linear_combination -s*q*h

/-- With a frozen continuous remainder, compare increments at each
site in µM. Cast before subtraction so a lost copy has a negative sign. -/
theorem rem_change (q x y : ℝ) (n m : ℕ) :
    rem q y m - rem q x n = (y - x) - ((m : ℝ) - n) * q := by
  unfold rem
  ring

/-- Two different counts at the same concentration separate the
reconstructed remainders by at least one quantum. -/
theorem count_separation {q : ℝ} (hq : 0 < q) (y : ℝ) {m k : ℕ} (hne : m ≠ k) :
    q ≤ |rem q y m - rem q y k| := by
  have step : (1 : ℝ) ≤ |(m : ℝ) - k| := by
    exact_mod_cast Int.one_le_abs (show (m : ℤ) - k ≠ 0 by omega)
  rw [rem_change, sub_self, zero_sub, abs_neg, abs_mul, abs_of_pos hq]
  exact le_mul_of_one_le_left hq.le step

/-- For a fixed site and endpoint, the strict half-quantum test admits
at most one count. The engine's quarter-quantum cap lies inside it. -/
theorem frozen_unique {q x y : ℝ} (hq : 0 < q) {n m k : ℕ}
    (hm : |rem q y m - rem q x n| < q / 2)
    (hk : |rem q y k - rem q x n| < q / 2) :
    m = k := by
  by_contra h
  have gap := (count_separation hq y h).trans
    (abs_sub_le (rem q y m) (rem q x n) (rem q y k))
  rw [abs_sub_comm (rem q x n) (rem q y k)] at gap
  linarith

/-- An unchanged total must keep its original count under the
strict site test, even if a second site cancels the count discrepancy. -/
theorem frozen_fixed_iff {q : ℝ} (hq : 0 < q) (x : ℝ) (n m : ℕ) :
    |rem q x m - rem q x n| < q / 4 ↔ m = n := by
  constructor
  · intro h
    by_contra hne
    linarith [count_separation hq x hne]
  · rintro rfl
    rw [sub_self, abs_zero]
    positivity

end
end CellsProofs.Chemistry.DiscreteJump

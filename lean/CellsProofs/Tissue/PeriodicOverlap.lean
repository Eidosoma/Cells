import Mathlib.Algebra.Order.Round
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Short-time overlap on one periodic axis

Work in periods. Before averaging by the squared width, the overlap
of two intervals of length 7/8 is the sum of translated triangles.
For a centered interval the local model is 7/8 − |y|. For an interval
displaced by a quarter or a half period it is 3/4. Both errors can be
bounded by the same Gaussian tail moment. -/

namespace CellsProofs.Tissue.PeriodicOverlap
open Filter MeasureTheory
open scoped Topology
noncomputable section

def overlap (x : ℝ) := ∑' k : ℤ, max 0 (7/8 - |x + (k : ℝ)|)

private theorem nearest (d : ℝ) (hd : -(1/2) ≤ d ∧ d ≤ 1/2) :
    overlap d = 3/4 + max 0 (1/8 - |d|) := by
  have away (k : ℤ) (hk : k ∉ ({-1, 0, 1} : Finset ℤ)) :
      max 0 (7/8 - |d + (k : ℝ)|) = 0 := by
    apply max_eq_left
    simp only [Finset.mem_insert, Finset.mem_singleton] at hk
    rcases (show k ≤ -2 ∨ 2 ≤ k by omega) with h | h
    · have h' : (k : ℝ) ≤ -2 := by exact_mod_cast h
      linarith [neg_le_abs (d + (k : ℝ))]
    · have h' : 2 ≤ (k : ℝ) := by exact_mod_cast h
      linarith [le_abs_self (d + (k : ℝ))]
  rw [overlap, tsum_eq_sum away]
  simp only [Finset.sum_insert (by decide : (-1 : ℤ) ∉ ({0,1} : Finset ℤ)),
    Finset.sum_insert (by decide : (0 : ℤ) ∉ ({1} : Finset ℤ)), Finset.sum_singleton,
    Int.cast_neg, Int.cast_one, Int.cast_zero, add_zero]
  rw [abs_of_nonpos (show d + -1 ≤ 0 by linarith),
    abs_of_nonneg (show 0 ≤ d + 1 by linarith),
    max_eq_right (show 0 ≤ 7/8 - |d| by linarith [(abs_le.mpr hd)])]
  rcases le_total 0 d with h | h
  · rw [abs_of_nonneg h, max_eq_left (show 7/8 - (d+1) ≤ 0 by linarith)]
    rcases le_total d (1/8) with h' | h'
    · rw [max_eq_left (show 7/8 - -(d + -1) ≤ 0 by linarith),
        max_eq_right (sub_nonneg.mpr h')]
      ring
    · rw [max_eq_right (show 0 ≤ 7/8 - -(d + -1) by linarith),
        max_eq_left (sub_nonpos.mpr h')]
      ring
  · rw [abs_of_nonpos h, max_eq_left (show 7/8 - -(d + -1) ≤ 0 by linarith)]
    rcases le_total (-d) (1/8) with h' | h'
    · rw [max_eq_left (show 7/8 - (d+1) ≤ 0 by linarith),
        max_eq_right (sub_nonneg.mpr h')]
      ring
    · rw [max_eq_right (show 0 ≤ 7/8 - (d+1) by linarith),
        max_eq_left (sub_nonpos.mpr h')]
      ring

/-- Reindex at the nearest period. At most three summands need testing
even when the point lies exactly halfway between two integers. -/
theorem complement (x : ℝ) :
    overlap x = 3/4 + max 0 (1/8 - |x - round x|) := by
  let d : ℝ := x - round x
  have hd : -(1/2) ≤ d ∧ d ≤ 1/2 := abs_le.mp (abs_sub_round x)
  have reindex : overlap x = overlap d := by
    unfold overlap
    rw [← (Equiv.addRight (-round x)).tsum_eq (fun k : ℤ => max 0 (7/8 - |x + k|))]
    refine tsum_congr fun k => ?_
    simp only [Equiv.coe_addRight, Int.cast_add, Int.cast_neg, d]
    rw [show x + ((k : ℝ) + -↑(round x)) = x - round x + (k : ℝ) by ring]
  exact reindex.trans (nearest d hd)

def tail (y : ℝ) := if |y| < 1/8 then 0 else |y|

theorem centered (y : ℝ) :
    overlap y - (7/8 - |y|) ∈ Set.Icc 0 (tail y) := by
  rw [complement, tail]
  split_ifs with h
  · obtain ⟨lo, hi⟩ := abs_lt.mp h
    have zr : round y = 0 := round_eq_zero_iff.mpr ⟨by linarith, by linarith⟩
    rw [zr, Int.cast_zero, sub_zero, max_eq_right (by linarith : 0 ≤ 1/8 - |y|)]
    constructor <;> linarith
  · have h' := abs_nonneg (y - round y)
    have le : max 0 (1/8 - |y - round y|) ≤ 1/8 := max_le (by norm_num) (by linarith)
    constructor <;> linarith [le_max_left (0:ℝ) (1/8 - |y - round y|)]

/-- A displacement that separates the two complements by at least 1/8
makes the small-displacement error exactly zero. -/
theorem displaced {d : ℝ} (hd : d ∈ Set.Icc (1/4 : ℝ) (3/4)) (y : ℝ) :
    overlap (d+y) - 3/4 ∈ Set.Icc 0 (tail y) := by
  rw [complement, add_sub_cancel_left, tail]
  refine ⟨le_max_left _ _, ?_⟩
  split_ifs with h
  · obtain ⟨lo, hi⟩ := abs_lt.mp h
    apply max_le le_rfl
    rcases (show round (d+y) ≤ 0 ∨ 1 ≤ round (d+y) by omega) with h' | h'
    · have hk : (round (d+y) : ℝ) ≤ 0 := by exact_mod_cast h'
      linarith [hd.1, le_abs_self (d + y - round (d+y))]
    · have hk : 1 ≤ (round (d+y) : ℝ) := by exact_mod_cast h'
      linarith [hd.2, neg_le_abs (d + y - round (d+y))]
  · exact max_le (abs_nonneg _) (by linarith [abs_nonneg (d + y - round (d+y))])

private theorem derivative {s : ℝ} (hs : 0 < s) (y : ℝ) :
    HasDerivAt (fun x : ℝ =>
      -(2*s / Real.sqrt Real.pi) * Real.exp (-(4*s^2)⁻¹ * x^2))
       (y * Real.exp (-(4*s^2)⁻¹ * y^2) / (s * Real.sqrt Real.pi)) y := by
  have h := (((hasDerivAt_pow 2 y).const_mul (-(4*s^2)⁻¹)).exp.const_mul
    (-(2*s / Real.sqrt Real.pi)))
  have hs' := hs.ne'
  have hp := (Real.sqrt_pos.mpr Real.pi_pos).ne'
  convert h using 1
  field_simp
  ring

private theorem finite_moment {s : ℝ} (hs : 0 < s) (a b : ℝ) :
    (∫ y in a..b, y * Real.exp (-(4*s^2)⁻¹ * y^2) / (s * Real.sqrt Real.pi)) =
      -(2*s / Real.sqrt Real.pi) * Real.exp (-(4*s^2)⁻¹ * b^2) -
      -(2*s / Real.sqrt Real.pi) * Real.exp (-(4*s^2)⁻¹ * a^2) := by
  have cont : Continuous (fun y : ℝ =>
      y * Real.exp (-(4*s^2)⁻¹ * y^2) / (s * Real.sqrt Real.pi)) := by
    fun_prop
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt
    (f := fun x : ℝ => -(2*s / Real.sqrt Real.pi) * Real.exp (-(4*s^2)⁻¹ * x^2))
    (fun x _ => derivative hs x) (cont.intervalIntegrable a b)

/-- One half of the Gaussian folded onto the other. The displacement
variance is 2s² with s = √(D Δt t) in periods. Integrating the folded
density times distance from a = 1/8 upwards bounds either error.
Taking a = 0 gives the mean absolute displacement. -/
theorem tail_moment {s : ℝ} (hs : 0 < s) (a : ℝ) :
    Tendsto (fun b : ℝ => ∫ y in a..b,
      y * Real.exp (-(4*s^2)⁻¹ * y^2) / (s * Real.sqrt Real.pi))
    atTop (𝓝 (2*s / Real.sqrt Real.pi * Real.exp (-(4*s^2)⁻¹ * a^2))) := by
  let k := (4*s^2)⁻¹
  let c := 2*s / Real.sqrt Real.pi
  have hk : 0 < k := by unfold k; positivity
  rw [funext (finite_moment hs a)]
  have h : Tendsto (fun x : ℝ => Real.exp (-k * x^2)) atTop (𝓝 0) :=
    Real.tendsto_exp_atBot.comp ((tendsto_pow_atTop two_ne_zero).const_mul_atTop_of_neg
      (neg_lt_zero.mpr hk))
  have lim := (h.const_mul (-c)).sub_const (-c * Real.exp (-k * a^2))
  rw [show -c * 0 - -c * Real.exp (-k * a^2) = c * Real.exp (-k * a^2) by ring] at lim
  exact lim

/-- The enclosure uses an integer number of halvings below the smallest
exponent on the short interval. The coefficient is an upper bound on
the mean absolute displacement after the width normalization. -/
theorem tail_halvings {x b B : ℝ} {n : ℕ} (hx : (n : ℝ) ≤ x)
    (hb : 0 ≤ b) (hB : b ≤ B) :
    b * Real.exp (-x) ≤ B / 2^n := by
  have e : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp 1]
  have h : (2 : ℝ)^n ≤ Real.exp x := by
    calc
      _ ≤ Real.exp 1 ^ n := pow_le_pow_left₀ (by norm_num) e _
      _ = Real.exp n := by rw [← Real.exp_nat_mul, mul_one]
      _ ≤ _ := Real.exp_le_exp.mpr hx
  rw [Real.exp_neg, ← div_eq_mul_inv]
  exact div_le_div₀ (hb.trans hB) hB (by positivity) h

end
end CellsProofs.Tissue.PeriodicOverlap

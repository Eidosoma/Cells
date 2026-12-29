import CellsProofs.Chemistry.FluxCurvature
import Mathlib.Data.Complex.ExponentialBounds

/-! # A resolution limit for the common log shift

For J = s (exp F − exp R), moving both logs together gives derivative J.
The two separate partials have magnitudes s exp F and s exp R. If both
are stored on a common grid of spacing q (fmol/s), even their exact
difference is a multiple of q. The six near-cancellation cases below
use the normal binary64 spacings for those magnitudes. All estimates
refer to real exponentials. We make no claim about compiler evaluation
order or the rounding of the exponential library. -/

namespace CellsProofs.Chemistry.ShiftResolution

open Real IdealFluxDerivative
noncomputable section

/-- A one-tick cushion inside the normal binade with spacing q. -/
def interior (q x : ℝ) : Prop :=
  (2^52 + 1)*q < x ∧ x < (2^53 - 1)*q

/-- The closest grid value kq still misses the derivative by over 1%. -/
structure Limit (F R s q : ℝ) (k : ℤ) : Prop where
  forward : interior q (s * exp F)
  reverse : interior q (s * exp R)
  nearest : ∀ m : ℤ, |signed F R s - k*q| ≤ |signed F R s - m*q|
  miss : |signed F R s| / 100 < |signed F R s - k*q|

/-- The obstruction holds for every pair of separately stored partials
on this grid, even if their difference is formed exactly. -/
theorem separate {F R s q : ℝ} {k : ℤ} (h : Limit F R s q k) (a b : ℤ) :
    let j := deriv (fun t => signed (F+t) (R+t) s) 0
    |j| / 100 < |j - (a*q - b*q)| := by
  dsimp only
  rw [(FluxCurvature.common_shift_derivatives F R s).1]
  simpa only [Int.cast_sub, sub_mul] using h.miss.trans_le (h.nearest (a-b))

/-- A nonnegative word within one tick of x. For a power-of-two tick,
the mantissa has at most 53 bits and the exponent is relative to q.
Allowing all exponents only broadens the set of possible words. -/
def stored (q x y : ℝ) : Prop :=
  |x-y| ≤ q ∧ ∃ m e : ℤ, 0 ≤ m ∧ m < 2^53 ∧ y = (m:ℝ) * 2^e * q

/-- No smaller spacing is available to a word close to an interior value. -/
theorem on_grid {q x y : ℝ} (band : interior q x) (word : stored q x y) :
    ∃ a : ℤ, y = a*q := by
  obtain ⟨near,m,e,hm,hm',rfl⟩ := word
  have hq : 0 ≤ q := (abs_nonneg _).trans near
  have lower : (2:ℝ)^52 < m * (2:ℝ)^e := by
    apply lt_of_mul_lt_mul_right _ hq
    linarith only [band.1,(abs_le.mp near).2]
  have he : 0 ≤ e := by
    by_contra! neg
    have h := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show e ≤ -1 by omega)
    have bound := mul_le_mul_of_nonneg_left h (show (0:ℝ) ≤ m by exact_mod_cast hm)
    norm_num at bound
    linarith only [lower,bound,show (m:ℝ) < 2^53 by exact_mod_cast hm']
  obtain ⟨i,rfl⟩ := Int.eq_ofNat_of_zero_le he
  exact ⟨m*2^i, by push_cast; rw [zpow_natCast]⟩

/-- Storing the two partial magnitudes to within a tick cannot recover
the common-shift derivative to 1% by subtraction. -/
theorem stored_difference {F R s q a b : ℝ} {k : ℤ} (h : Limit F R s q k)
    (ha : stored q (s * exp F) a) (hb : stored q (s * exp R) b) :
    let j := deriv (fun t => signed (F+t) (R+t) s) 0
    |j| / 100 < |j - (a-b)| := by
  obtain ⟨i,rfl⟩ := on_grid h.forward ha
  obtain ⟨j,rfl⟩ := on_grid h.reverse hb
  exact separate h i j

/-- Reversing the logs changes only the sign of the closest grid value. -/
theorem swap {F R s q : ℝ} {k : ℤ} (h : Limit F R s q k) : Limit R F s q (-k) := by
  have flip : signed R F s = -signed F R s := by rw [signed_eq, signed_eq]; ring
  have diff (i : ℤ) : |signed R F s - ((-i : ℤ) : ℝ)*q| = |signed F R s - i*q| := by
    rw [flip, Int.cast_neg, neg_mul, neg_sub_neg, abs_sub_comm]
  refine ⟨h.reverse, h.forward, ?_, ?_⟩
  · intro m
    have p := h.nearest (-m)
    rw [← diff (-m), neg_neg] at p
    rwa [diff]
  · rw [diff, flip, abs_neg]
    exact h.miss

private theorem closest {j q : ℝ} {k : ℤ} (hq : 0 < q)
    (lo : ((k:ℝ)-1/2)*q < j) (hi : j < ((k:ℝ)+1/2)*q) (m : ℤ) :
    |j - k*q| ≤ |j - m*q| := by
  have hr : round (j/q) = k := by
    rw [round_eq, Int.floor_eq_iff]
    have hl := (lt_div_iff₀ hq).2 lo
    have hu := (div_lt_iff₀ hq).2 hi
    constructor <;> linarith
  have h := round_le (j/q) m
  have sub (z : ℝ) : j/q - z = (j - z*q)/q := by field_simp; ring
  rw [hr, sub, sub, abs_div, abs_div, abs_of_pos hq] at h
  exact (div_le_div_iff_of_pos_right hq).mp h

private theorem change (f h : ℝ) (small : |h| ≤ 1) :
    |signed (f+h) f 3 - 3 * exp f * h| ≤ 3 * exp f * h^2 := by
  rw [signed_eq, exp_add, show 3 * (exp f * exp h - exp f) - 3 * exp f * h =
    3 * exp f * (exp h - 1 - h) by ring, abs_mul, abs_of_pos (by positivity : 0 < 3 * exp f)]
  exact mul_le_mul_of_nonneg_left (abs_exp_sub_one_sub_id_le small) (by positivity)

private theorem exp_twenty : 485000000 < exp 20 ∧ exp 20 < 486000000 := by
  have h : exp 20 = exp 1 ^ 20 := by simpa using exp_nat_mul 1 20
  rw [h]
  constructor
  · exact lt_of_lt_of_le (by norm_num : (485000000:ℝ) < 2.7182818283^20)
      (pow_le_pow_left₀ (by norm_num) exp_one_gt_d9.le 20)
  · exact lt_of_le_of_lt (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 20) (by norm_num)

/-- In the test closest to zero, both partial magnitudes lie in [2,4).
The common-shift signal is less than half a tick, so zero is optimal. -/
theorem near_zero : Limit (1/2^55) 0 3 (1/2^51) 0 := by
  rw [← zero_add (1/2^55 : ℝ)]
  obtain ⟨l,u⟩ := abs_le.mp (change 0 (1/2^55) (by norm_num [abs_le]))
  have eq := signed_eq (0 + 1/2^55) 0 3
  rw [exp_zero] at l u eq
  refine ⟨?_, ?_, closest (by norm_num) ?_ ?_, ?_⟩
  · unfold interior
    constructor <;> linarith only [l,u,eq]
  · rw [exp_zero]
    norm_num [interior]
  · push_cast
    linarith only [l]
  · push_cast
    linarith only [u]
  · rw [Int.cast_zero, zero_mul, sub_zero, abs_of_pos (by linarith only [l])]
    linarith only [l]

/-- The upper pair of adjacent log values gives about 21.69 ticks. -/
theorem near_twenty : Limit (20 + 1/2^48) 20 3 (1/2^22) 22 := by
  obtain ⟨l,u⟩ := abs_le.mp (change 20 (1/2^48) (by norm_num [abs_le]))
  obtain ⟨lo,hi⟩ := exp_twenty
  have eq := signed_eq (20 + 1/2^48) 20 3
  refine ⟨?_, ?_, closest (by norm_num) ?_ ?_, ?_⟩
  · unfold interior
    constructor <;> linarith only [l,u,lo,hi,eq]
  · unfold interior
    constructor <;> linarith only [lo,hi]
  · push_cast
    linarith only [l,lo]
  · push_cast
    linarith only [u,hi]
  · push_cast
    rw [abs_of_pos (by linarith only [l,lo]), abs_of_neg (by linarith only [u,hi])]
    linarith only [u,hi]

/-- The lower pair gives about −26.56 ticks in this order. -/
theorem near_neg_twenty : Limit (-20 - 1/2^48) (-20) 3 (1/2^80) (-27) := by
  rw [sub_eq_add_neg]
  obtain ⟨l,u⟩ := abs_le.mp (change (-20) (-(1/2^48)) (by norm_num [abs_le]))
  have lo : 1/486000000 < exp (-20) := by
    rw [exp_neg, ← one_div]
    exact one_div_lt_one_div_of_lt (exp_pos _) exp_twenty.2
  have hi : exp (-20) < 1/485000000 := by
    rw [exp_neg, ← one_div]
    exact one_div_lt_one_div_of_lt (by norm_num) exp_twenty.1
  have eq := signed_eq (-20 + -(1/2^48)) (-20) 3
  refine ⟨?_, ?_, closest (by norm_num) ?_ ?_, ?_⟩
  · unfold interior
    constructor <;> linarith only [l,u,lo,hi,eq]
  · unfold interior
    constructor <;> linarith only [lo,hi]
  · push_cast
    linarith only [l,hi]
  · push_cast
    linarith only [u,lo]
  · push_cast
    rw [abs_of_neg (by linarith only [u,lo]), abs_of_pos (by linarith only [l,hi])]
    linarith only [l,hi]

private theorem lower_partial :
    7475345497074586.34 < 3 * exp (-20) * 2^80 ∧
    3 * exp (-20) * 2^80 < 7475345497074586.36 := by
  obtain ⟨l,u⟩ := abs_le.mp exp_one_near_20
  have low : 2.71828182845904523534 < exp 1 := by linarith only [l]
  have high : exp 1 < 2.71828182845904523539 := by linarith only [u]
  have h : exp 20 = exp 1 ^ 20 := by simpa using exp_nat_mul 1 20
  rw [exp_neg, ← div_eq_mul_inv, div_mul_eq_mul_div]
  constructor
  · rw [lt_div_iff₀ (exp_pos _), h]
    exact lt_of_le_of_lt
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (exp_pos 1).le high.le 20) (by norm_num))
      (by norm_num)
  · rw [div_lt_iff₀ (exp_pos _), h]
    exact lt_of_lt_of_le (by norm_num)
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) low.le 20) (by norm_num))

private theorem nearest_integer {x : ℝ} {k : ℤ} (lo : (k:ℝ)-1/2 < x)
    (hi : x < (k:ℝ)+1/2) : round x = k := by
  rw [round_eq, Int.floor_eq_iff]
  constructor <;> linarith

/-- In the negative-log example, rounding each magnitude to nearest gives
a different answer from rounding the derivative directly to the same grid.
All three values avoid ties. Expressed in units of 2⁻⁸⁰ fmol/s. -/
theorem separate_rounding :
    let a := 3 * exp (-20 - 1/2^48) * 2^80
    let b := 3 * exp (-20) * 2^80
    round a - round b = -26 ∧ round (a-b) = -27 := by
  obtain ⟨lo,hi⟩ := lower_partial
  obtain ⟨l,u⟩ := abs_le.mp (change (-20) (-(1/2^48)) (by norm_num [abs_le]))
  rw [signed_eq, ← sub_eq_add_neg] at l u
  have ha : round (3 * exp (-20 - 1/2^48) * 2^80) = 7475345497074560 := by
    apply nearest_integer <;> push_cast <;> linarith only [lo,hi,l,u]
  have hb : round (3 * exp (-20) * 2^80) = 7475345497074586 := by
    apply nearest_integer <;> push_cast <;> linarith only [lo,hi]
  refine ⟨by rw [ha,hb]; norm_num, ?_⟩
  apply nearest_integer <;> push_cast <;> linarith only [lo,hi,l,u]

end
end CellsProofs.Chemistry.ShiftResolution

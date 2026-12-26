import CellsProofs.Chemistry.GardCache
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

/-! # Signed receptor scores and weighted activity (D557)

The first part concerns *already formed* binary words in units of a common tick.
Exponent range, products, division, logarithms and the final rounding to one word
are separate numerical questions. The second part uses positive real activities.
-/

namespace CellsProofs.Chemistry.CollectiveActivity

open GardCache

private theorem signed_error (op : Arithmetic) {x : ℤ} (hx : |x| ≤ 2^106 + 2^52) :
    |x - op.round x| ≤ 2^52 := by
  obtain ⟨hl, hu⟩ := abs_le.mp hx
  by_cases h : 0 ≤ x
  · exact high_error op (by omega) hu
  have w : Word (-op.round (-x)) := by
    obtain ⟨m, e, hm, he⟩ := op.represented (-x)
    exact ⟨-m, e, by simpa using hm, by rw [he, neg_mul]⟩
  apply (op.nearest x _ w).trans
  rw [show x - -op.round (-x) = -(-x - op.round (-x)) by ring, abs_neg]
  exact high_error op (x := -x) (by omega) (by omega)

/-- Either sign is allowed for both the running score and the updated score.
The two errors together fit in one binary word. -/
theorem signed_add (op : Arithmetic) {x b : ℤ} (hx : |x| < 2^106) (hb : Word b)
    (hn : |x + b| < 2^106) : add op (cache op x) b = cache op (x + b) := by
  have old := abs_le.mp (signed_error op (x := x) (by omega))
  have hn' := abs_lt.mp hn
  have err := abs_le.mp (signed_error op (x := op.round x + b) (by apply abs_le.mpr; omega))
  have fit : Word ((op.round x + b - op.round (op.round x + b)) + (x - op.round x)) :=
    ⟨(op.round x + b - op.round (op.round x + b)) + (x - op.round x), 0,
      by apply abs_le.mpr; norm_num at old err ⊢; omega, by simp⟩
  unfold add parts cache
  simp only [op.twoSum_spec _ _ (op.represented _) hb, round_word op fit,
    op.twoSum_spec _ _ (op.represented _) fit]
  rw [show op.round (op.round x + b) +
      (op.round x + b - op.round (op.round x + b) + (x - op.round x)) =
        x + b by ring]

/-- A sufficient condition valid in any summation order, including long scan rows. -/
theorem signed_fold (op : Arithmetic) (bs : List ℤ) (x : ℤ)
    (hw : ∀ b ∈ bs, Word b) (h : |x| + (bs.map abs).sum < 2^106) :
    bs.foldl (add op) (cache op x) = cache op (x + bs.sum) := by
  induction bs generalizing x with
  | nil => simp
  | cons b bs ih =>
    have ht : 0 ≤ (bs.map abs).sum := List.sum_nonneg (by simp)
    simp only [List.map_cons, List.sum_cons] at h
    have hn : |x + b| + (bs.map abs).sum < 2^106 := by
      have := abs_add_le x b
      omega
    have hb := abs_nonneg b
    rw [List.foldl_cons, signed_add op (by omega) (hw b (by simp)) (by omega),
      ih _ (fun a ha => hw a (List.mem_cons_of_mem _ ha)) hn, List.sum_cons, add_assoc]

noncomputable section
variable {I : Type*} [Fintype I] (w a : I → ℝ)

/-- With the same exact contributions, relabelling the inputs leaves a single
team's logistic response unchanged for any affine gain and offset. -/
theorem relabel {xs ys : List ℝ} (h : xs.Perm ys) (gain offset : ℝ) :
    1 / (1 + Real.exp (-(gain * xs.sum + offset))) =
    1 / (1 + Real.exp (-(gain * ys.sum + offset))) := by
  rw [h.sum_eq]

/-- A zero-weight channel is masked before taking logs. -/
def shifted (m : ℝ) (i : I) : ℝ :=
  if 0 < w i then Real.exp (Real.log (w i) + Real.log (a i) - m) else 0

/-- Choosing a positive channel as pivot puts the argument of log1p in [0,∞). -/
theorem pivot (j : I) (hj : 0 < w j) :
    0 ≤ (∑ i, shifted w a (Real.log (w j) + Real.log (a j)) i) - 1 := by
  apply sub_nonneg.mpr
  have h (i : I) (_ : i ∈ Finset.univ) :
      0 ≤ shifted w a (Real.log (w j) + Real.log (a j)) i := by
    unfold shifted
    split <;> positivity
  simpa [shifted, hj] using Finset.single_le_sum h (Finset.mem_univ j)

/-- The pivot cancels exactly, even for unnormalised custom weights. -/
theorem weighted_log (m : ℝ) (hw : ∀ i, 0 ≤ w i) (ha : ∀ i, 0 < a i)
    (hp : ∃ j, 0 < w j) :
    m + Real.log (1 + ((∑ i, shifted w a m i) - 1)) = Real.log (∑ i, w i * a i) := by
  have h : (∑ i, shifted w a m i) = (∑ i, w i * a i) / Real.exp m := by
    rw [div_eq_mul_inv, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hi : 0 < w i
    · rw [shifted, if_pos hi, Real.exp_sub, Real.exp_add, Real.exp_log hi,
        Real.exp_log (ha i), div_eq_mul_inv]
    · simp [shifted, hi, le_antisymm (le_of_not_gt hi) (hw i)]
  obtain ⟨j, hj⟩ := hp
  have hs : 0 < ∑ i, w i * a i :=
    Finset.sum_pos' (fun i _ => mul_nonneg (hw i) (ha i).le)
      ⟨j, Finset.mem_univ _, mul_pos hj (ha j)⟩
  rw [add_sub_cancel, h, Real.log_div hs.ne' (Real.exp_pos m).ne', Real.log_exp]
  ring

/-- Summing both modes recovers the row weight. Only normalised rows give one. -/
theorem complementary :
    (∑ i, w i * a i) + (∑ i, w i * (1 - a i)) = ∑ i, w i := by
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- For one team, let d be the weighted sensor sum less the setpoint
in numerator units. Masking the response changes nothing exactly when
at least one factor is zero. This remains true at any finite offset. -/
theorem mask_iff (gain site d offset : ℝ) {scale : ℝ} (hs : 0 < scale) :
    1 / (1 + Real.exp (-(gain * (site * (d / scale)) + offset))) =
      1 / (1 + Real.exp (-offset)) ↔ gain = 0 ∨ site = 0 ∨ d = 0 := by
  simp [one_div, Real.exp_eq_exp, mul_eq_zero, div_eq_zero_iff, hs.ne']

end
end CellsProofs.Chemistry.CollectiveActivity

import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Linarith

/-! # Reading a concentration profile with an unobserved right edge

Use x = distance / channel width and c = concentration / stock concentration.
The full mean is the integral from 0 to 1. The first reflecting-wall cosine
coefficient weights this same integral by 2 cos(π x). The bounds below
address missing coverage only. Error on the observed part is separate.
-/

namespace CellsProofs.Tissue.PartialProfile
open MeasureTheory
noncomputable section

/-- An arbitrary bounded completion can contribute any amount in this
interval. The completion need only be continuous on the missing strip. -/
theorem mean_range {a : ℝ} (ha : a < 1) (visible target : ℝ) :
    (∃ c : ℝ → ℝ, ContinuousOn c (Set.Icc a 1) ∧ (∀ x ∈ Set.Icc a 1, c x ∈ Set.Icc (0 : ℝ) 1) ∧
      visible + (∫ x in a..1, c x) = target) ↔
    visible ≤ target ∧ target ≤ visible + (1 - a) := by
  constructor
  · rintro ⟨c, hc, hb, rfl⟩
    constructor
    · exact le_add_of_nonneg_right (intervalIntegral.integral_nonneg ha.le fun x hx =>
        (hb x hx).1)
    · have h := intervalIntegral.integral_mono_on (μ := volume) ha.le
        (hc.intervalIntegrable_of_Icc ha.le)
        (intervalIntegrable_const (c := (1 : ℝ))) fun x hx => (hb x hx).2
      exact add_le_add le_rfl (by simpa using h)
  · rintro ⟨hl, hu⟩
    have hm := sub_pos.mpr ha
    refine ⟨fun _ => (target - visible)/(1 - a), continuousOn_const, ?_, ?_⟩
    · exact fun _ _ => ⟨div_nonneg (sub_nonneg.mpr hl) hm.le,
        (div_le_one hm).mpr (by linarith)⟩
    · rw [intervalIntegral.integral_const, smul_eq_mul, mul_div_cancel₀ _ hm.ne']
      ring

/-- The missing part lies in the negative half of the cosine. Its
contribution is bounded in one direction, even for an unknown shape. -/
def edge (a : ℝ) (c : ℝ → ℝ) := ∫ x in a..1, 2 * c x * Real.cos (Real.pi * x)

theorem edge_bounds {a : ℝ} (ha : 1/2 ≤ a) (hb : a ≤ 1)
    {c : ℝ → ℝ} (hc : ContinuousOn c (Set.Icc a 1))
    (h : ∀ x ∈ Set.Icc a 1, c x ∈ Set.Icc (0 : ℝ) 1) :
    -2 * (1 - a) ≤ edge a c ∧ edge a c ≤ 0 := by
  have hi : IntervalIntegrable (fun x => 2 * c x * Real.cos (Real.pi * x)) volume a 1 :=
    ((continuousOn_const.mul hc).mul
      (Real.continuous_cos.comp (continuous_const.mul continuous_id)).continuousOn
    ).intervalIntegrable_of_Icc hb
  constructor
  · have hlow := intervalIntegral.integral_mono_on hb
      (intervalIntegrable_const (c := (-2 : ℝ))) hi (by
        intro x hx
        have h1 := mul_le_mul_of_nonneg_left (Real.neg_one_le_cos (Real.pi*x))
          (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (h x hx).1)
        linarith [(h x hx).2])
    rw [intervalIntegral.integral_const, smul_eq_mul, mul_comm] at hlow
    exact hlow
  · have hz : (∫ _ in a..(1 : ℝ), (0 : ℝ)) = 0 := by simp
    unfold edge
    rw [← hz]
    apply intervalIntegral.integral_mono_on hb hi intervalIntegrable_const
    intro x hx
    have lo := mul_le_mul_of_nonneg_left (ha.trans hx.1) Real.pi_pos.le
    have hi' := mul_le_mul_of_nonneg_left hx.2 Real.pi_pos.le
    exact mul_nonpos_of_nonneg_of_nonpos (mul_nonneg (by norm_num) (h x hx).1)
      (Real.cos_nonpos_of_pi_div_two_le_of_le (by linarith) (by linarith [Real.pi_pos]))

/-- If the two observed partial projections differ by enough to pay for
one missing strip and both read-off errors, the full coefficient fell.
No equality of means is assumed. -/
theorem resolved_drop {a u v err early late : ℝ}
    (hu : u - err ≤ early) (hv : late ≤ v + err)
    (hgap : 2 * (1 - a) + 2 * err < u - v)
    (ha : 1/2 ≤ a) (hb : a ≤ 1)
    {c d : ℝ → ℝ} (hc : ContinuousOn c (Set.Icc a 1)) (hd : ContinuousOn d (Set.Icc a 1))
    (h : ∀ x ∈ Set.Icc a 1, c x ∈ Set.Icc (0 : ℝ) 1)
    (k : ∀ x ∈ Set.Icc a 1, d x ∈ Set.Icc (0 : ℝ) 1) :
    late + edge a d < early + edge a c := by
  linarith [(edge_bounds ha hb hc h).1, (edge_bounds ha hb hd k).2]

end
end CellsProofs.Tissue.PartialProfile

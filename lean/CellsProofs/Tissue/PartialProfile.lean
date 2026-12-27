import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.Linarith

/-! # Reading a concentration profile with an unobserved right edge

Use x = distance / channel width and c = concentration / stock concentration.
The full mean is the integral from 0 to 1. The first reflecting-wall cosine
coefficient weights this same integral by 2 cos(π x). We first bound
the contribution of the missing strip. On the visible interval we then
bound the projection from ranges between neighboring markers. The final
result combines both bounds without choosing an interpolation curve.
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

/-- Contribution of one interval to the first cosine coefficient. -/
def part (a b : ℝ) (c : ℝ → ℝ) := ∫ x in a..b, 2 * c x * Real.cos (Real.pi * x)

/-- Signed weight of a whole interval. Split any interval crossing x = 1/2
before taking absolute weights. Otherwise the two signs can cancel. -/
def weight (a b : ℝ) :=
  2 / Real.pi * (Real.sin (Real.pi * b) - Real.sin (Real.pi * a))

theorem constant_part (a b v : ℝ) : part a b (fun _ => v) = v * weight a b := by
  have h : (∫ x in Real.pi * a..Real.pi * b, Real.cos x) =
      Real.sin (Real.pi * b) - Real.sin (Real.pi * a) :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => Real.hasDerivAt_sin x)
      (Real.continuous_cos.intervalIntegrable _ _)
  unfold part weight
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_comp_mul_left
    Real.cos Real.pi_ne_zero, h, smul_eq_mul, div_eq_mul_inv]
  ring

/-- Bound the first cosine error without choosing an interpolation curve.
The radius includes uncertainty on both markers and any permitted overshoot. -/
theorem part_error {a b v r : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1)
    (side : b ≤ 1/2 ∨ 1/2 ≤ a) {c : ℝ → ℝ} (hc : Continuous c)
    (cover : ∀ x ∈ Set.Icc a b, |c x - v| ≤ r) :
    |part a b c - v * weight a b| ≤ r * |weight a b| := by
  have integrable {f : ℝ → ℝ} (hf : Continuous f) :
      IntervalIntegrable (fun x => 2 * f x * Real.cos (Real.pi * x)) volume a b :=
    ((continuous_const.mul hf).mul
      (Real.continuous_cos.comp (continuous_const.mul continuous_id))).intervalIntegrable _ _
  have mono {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g)
      (h : ∀ x ∈ Set.Icc a b, 2 * f x * Real.cos (Real.pi * x) ≤
          2 * g x * Real.cos (Real.pi * x)) : part a b f ≤ part a b g :=
    intervalIntegral.integral_mono_on hab (integrable hf) (integrable hg) h
  have lo (x : ℝ) (hx : x ∈ Set.Icc a b) : 2 * (v - r) ≤ 2 * c x := by
    linarith [(abs_le.mp (cover x hx)).1]
  have hi (x : ℝ) (hx : x ∈ Set.Icc a b) : 2 * c x ≤ 2 * (v + r) := by
    linarith [(abs_le.mp (cover x hx)).2]
  have hr := (abs_nonneg _).trans (cover a ⟨le_rfl, hab⟩)
  rw [abs_le]
  rcases side with left | right
  · have hs (x : ℝ) (hx : x ∈ Set.Icc a b) : 0 ≤ Real.cos (Real.pi * x) := by
      apply Real.cos_nonneg_of_neg_pi_div_two_le_of_le
      · linarith [Real.pi_pos, mul_nonneg Real.pi_pos.le (ha.trans hx.1)]
      · linarith [mul_le_mul_of_nonneg_left (hx.2.trans left) Real.pi_pos.le]
    have hl := mono (continuous_const (y := v-r)) hc fun x hx =>
      mul_le_mul_of_nonneg_right (lo x hx) (hs x hx)
    have hu := mono hc (continuous_const (y := v+r)) fun x hx =>
      mul_le_mul_of_nonneg_right (hi x hx) (hs x hx)
    rw [constant_part] at hl hu
    constructor <;> linarith [mul_le_mul_of_nonneg_left (le_abs_self (weight a b)) hr]
  · have hs (x : ℝ) (hx : x ∈ Set.Icc a b) : Real.cos (Real.pi * x) ≤ 0 := by
      apply Real.cos_nonpos_of_pi_div_two_le_of_le
      · linarith [mul_le_mul_of_nonneg_left (right.trans hx.1) Real.pi_pos.le]
      · linarith [Real.pi_pos, mul_le_mul_of_nonneg_left (hx.2.trans hb) Real.pi_pos.le]
    have hl := mono (continuous_const (y := v+r)) hc fun x hx =>
      mul_le_mul_of_nonpos_right (hi x hx) (hs x hx)
    have hu := mono hc (continuous_const (y := v-r)) fun x hx =>
      mul_le_mul_of_nonpos_right (lo x hx) (hs x hx)
    rw [constant_part] at hl hu
    constructor <;> linarith [mul_le_mul_of_nonneg_left (neg_le_abs (weight a b)) hr]

/-- On each interval use the two neighboring readings with a common allowance.
The allowance must also cover any excursion outside their range. -/
theorem between_markers (y z value e : ℝ)
    (h : min y z - e ≤ value ∧ value ≤ max y z + e) :
    |value - (y+z)/2| ≤ |z-y|/2 + e := by
  rcases le_total y z with hy | hz
  · rw [min_eq_left hy, max_eq_right hy] at h
    rw [abs_of_nonneg (sub_nonneg.mpr hy), abs_le]
    constructor <;> linarith
  · rw [min_eq_right hz, max_eq_left hz] at h
    rw [abs_of_nonpos (sub_nonpos.mpr hz), abs_le]
    constructor <;> linarith

/-- The grid starts at the left wall. Centers and radii are indexed by
interval. A split at 1/2 keeps both bounds of the original interval. -/
structure Grid (n : ℕ) where
  x : ℕ → ℝ
  start : x 0 = 0
  spans : ∀ i < n, 0 ≤ x i ∧ x i ≤ x (i+1) ∧ x (i+1) ≤ 1 ∧
    (x (i+1) ≤ 1/2 ∨ 1/2 ≤ x i)

variable {n : ℕ}

def estimate (g : Grid n) (v : ℕ → ℝ) :=
  ∑ i ∈ Finset.range n, v i * weight (g.x i) (g.x (i+1))

def budget (g : Grid n) (r : ℕ → ℝ) :=
  ∑ i ∈ Finset.range n, r i * |weight (g.x i) (g.x (i+1))|

def Covers (g : Grid n) (v r : ℕ → ℝ) (c : ℝ → ℝ) : Prop :=
  ∀ i < n, ∀ x ∈ Set.Icc (g.x i) (g.x (i+1)), |c x - v i| ≤ r i

theorem grid_error {g : Grid n} {v r : ℕ → ℝ} {c : ℝ → ℝ}
    (hc : Continuous c) (h : Covers g v r c) :
    |part 0 (g.x n) c - estimate g v| ≤ budget g r := by
  have hsplit : (∑ i ∈ Finset.range n, part (g.x i) (g.x (i+1)) c) =
      part 0 (g.x n) c := by
    unfold part
    rw [intervalIntegral.sum_integral_adjacent_intervals, g.start]
    exact fun _ _ => ((continuous_const.mul hc).mul
      (Real.continuous_cos.comp (continuous_const.mul continuous_id))).intervalIntegrable _ _
  rw [← hsplit, estimate, ← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro i hi
  have hi' := Finset.mem_range.mp hi
  obtain ⟨ha, hab, hb, side⟩ := g.spans i hi'
  exact part_error ha hab hb side hc (h i hi')

/-- Two sets of marker ranges give a lower bound on the full signed drop.
Both missing contributions have the same sign, so only one strip width
enters the bound, even when the two unobserved profiles differ. -/
theorem sampled_drop {g : Grid n} (ha : 1/2 ≤ g.x n) (hb : g.x n ≤ 1)
    {u r v s : ℕ → ℝ} {c d : ℝ → ℝ} (hc : Continuous c) (hd : Continuous d)
    (he : Covers g u r c) (hl : Covers g v s d)
    (h : ∀ x ∈ Set.Icc (g.x n) 1, c x ∈ Set.Icc (0 : ℝ) 1)
    (k : ∀ x ∈ Set.Icc (g.x n) 1, d x ∈ Set.Icc (0 : ℝ) 1) :
    estimate g u - estimate g v - budget g r - budget g s - 2 * (1 - g.x n) ≤
      part 0 1 c - part 0 1 d := by
  have split {f : ℝ → ℝ} (hf : Continuous f) :
      part 0 1 f = part 0 (g.x n) f + edge (g.x n) f := by
    have hi : Continuous (fun x => 2 * f x * Real.cos (Real.pi * x)) :=
      (continuous_const.mul hf).mul
        (Real.continuous_cos.comp (continuous_const.mul continuous_id))
    exact (intervalIntegral.integral_add_adjacent_intervals
      (hi.intervalIntegrable _ _) (hi.intervalIntegrable _ _)).symm
  rw [split hc, split hd]
  linarith [(abs_le.mp (grid_error hc he)).1, (abs_le.mp (grid_error hd hl)).2,
    (edge_bounds ha hb hc.continuousOn h).1, (edge_bounds ha hb hd.continuousOn k).2]

end
end CellsProofs.Tissue.PartialProfile

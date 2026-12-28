import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Integrals
import Mathlib.Data.Complex.ExponentialBounds
import Mathlib.Data.Real.Pi.Bounds
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Gaussian averages of the small gap in a periodic cube

In period units a gap of half-width a has triangular overlap. Write a
triangle as three positive parts. For a Gaussian displacement of width b,
each positive part reduces to an integral with threshold r = x/b and density
exp(−t²)/√π. The alternating bounds below work for every r ≥ 0. They do not
require that the first terms decrease, or that a floating-point sum retain
the cancellation. -/

namespace CellsProofs.Tissue.GaussianGap
open Real MeasureTheory
noncomputable section

/-- The central image needs a negative first threshold. -/
theorem triangle {a : ℝ} (ha : 0 ≤ a) (m y : ℝ) :
    max 0 (a - |y - m|) =
      max 0 (y - (m-a)) - 2 * max 0 (y - m) + max 0 (y - (m+a)) := by
  rcases le_total y m with h | h
  · rw [abs_of_nonpos (sub_nonpos.mpr h), max_eq_left (sub_nonpos.mpr h),
      max_eq_left (by linarith : y - (m+a) ≤ 0)]
    ring_nf
  · rw [abs_of_nonneg (sub_nonneg.mpr h), max_eq_right (sub_nonneg.mpr h),
      max_eq_right (by linarith : 0 ≤ y - (m-a))]
    rcases le_total (y-m) a with ha' | ha'
    · rw [max_eq_right (sub_nonneg.mpr ha'), max_eq_left (by linarith : y-(m+a) ≤ 0)]
      ring
    · rw [max_eq_left (sub_nonpos.mpr ha'), max_eq_right (by linarith : 0 ≤ y-(m+a))]
      ring

private def poly (n : ℕ) (x : ℝ) :=
  ∑ i ∈ Finset.range n, ((-1 : ℝ)^i / i.factorial) * x^i

private theorem poly_cont (n : ℕ) : Continuous (poly n) := by
  unfold poly
  exact continuous_finset_sum _ fun _ _ => continuous_const.mul (continuous_id.pow _)

private theorem poly_step (n : ℕ) (x : ℝ) :
    poly (n+1) x = 1 - ∫ t in (0:ℝ)..x, poly n t := by
  induction n with
  | zero => simp [poly]
  | succ n ih =>
    have hs (j : ℕ) (t : ℝ) :
        poly (j+1) t = poly j t + (-1 : ℝ)^j / j.factorial * t^j :=
      Finset.sum_range_succ _ _
    have cont : Continuous (fun t : ℝ => (-1 : ℝ)^n / n.factorial * t^n) :=
      continuous_const.mul (continuous_id.pow _)
    rw [hs, ih]
    simp_rw [hs n]
    rw [intervalIntegral.integral_add ((poly_cont n).intervalIntegrable _ _)
      (cont.intervalIntegrable _ _), intervalIntegral.integral_const_mul, integral_pow,
      zero_pow (Nat.succ_ne_zero _), sub_zero, Nat.factorial_succ, pow_succ (-1 : ℝ)]
    push_cast
    rw [div_mul_eq_div_div]
    ring

private theorem alternating (n : ℕ) (x : ℝ) (hx : 0 ≤ x) :
    0 ≤ (-1 : ℝ)^n * (exp (-x) - poly n x) := by
  induction n generalizing x with
  | zero => simp [poly, (exp_pos _).le]
  | succ n ih =>
    have cont : Continuous (fun t : ℝ => exp (-t)) := continuous_id.neg.rexp
    have step : (∫ t in (0:ℝ)..x, exp (-t)) = 1 - exp (-x) := by
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
        (f := fun t => -exp (-t)) (fun t _ => by
          simpa using (hasDerivAt_id' t).neg.exp.neg) (cont.intervalIntegrable _ _)]
      simp [sub_eq_add_neg, add_comm]
    have h : 0 ≤ ∫ t in (0:ℝ)..x, (-1 : ℝ)^n * (exp (-t) - poly n t) :=
      intervalIntegral.integral_nonneg hx fun t ht => ih t ht.1
    rw [intervalIntegral.integral_const_mul,
      intervalIntegral.integral_sub (cont.intervalIntegrable _ _) ((poly_cont n).intervalIntegrable _ _),
      step] at h
    rw [pow_succ, poly_step]
    linarith only [h]

/-- H_n(r) = 1 + the first n powers of r² in the image calculation. -/
def series (n : ℕ) (r : ℝ) :=
  1 + ∑ i ∈ Finset.range n, (-1 : ℝ)^i * (r^2)^(i+1) /
    (((i+1).factorial : ℝ) * (2*i+1))

private theorem term (n : ℕ) (r : ℝ) :
    2 * (∫ t in (0:ℝ)..r, (r-t) * ((-1 : ℝ)^n / n.factorial * (t^2)^n)) =
      (-1 : ℝ)^n * (r^2)^(n+1) / (((n+1).factorial : ℝ) * (2*n+1)) := by
  have h (t : ℝ) : (r-t) * ((-1 : ℝ)^n / n.factorial * (t^2)^n) =
      (-1 : ℝ)^n / n.factorial * (r*t^(2*n) - t^(2*n+1)) := by
    rw [← pow_mul, pow_succ]
    ring
  simp_rw [h]
  have hp (j : ℕ) : Continuous (fun t : ℝ => t^j) := by fun_prop
  have hc : Continuous (fun t : ℝ => r*t^(2*n)) := by fun_prop
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
    (hc.intervalIntegrable _ _) ((hp (2*n+1)).intervalIntegrable _ _),
    intervalIntegral.integral_const_mul,
    integral_pow, integral_pow, zero_pow (Nat.succ_ne_zero _), zero_pow (Nat.succ_ne_zero _),
    Nat.factorial_succ, ← pow_mul r 2, Nat.mul_succ, pow_succ r (2*n+1), pow_succ r (2*n)]
  push_cast
  have fact : 0 < (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
  field_simp
  ring

private theorem series_int (n : ℕ) (r : ℝ) :
    series n r = 1 + 2 * ∫ t in (0:ℝ)..r, (r-t) * poly n (t^2) := by
  unfold series poly
  simp_rw [Finset.mul_sum]
  rw [intervalIntegral.integral_finset_sum (fun i _ => by
    apply Continuous.intervalIntegrable
    fun_prop), Finset.mul_sum]
  simp_rw [term]

/-- Finite-interval part of the Gaussian moment. -/
def core (r : ℝ) := 1 + 2 * ∫ t in (0:ℝ)..r, (r-t) * exp (-(t^2))

theorem series_side (n : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    0 ≤ (-1 : ℝ)^n * (core r - series n r) := by
  have h : 0 ≤ ∫ t in (0:ℝ)..r,
      (-1 : ℝ)^n * ((r-t)*exp (-(t^2)) - (r-t)*poly n (t^2)) := by
    apply intervalIntegral.integral_nonneg hr
    intro t ht
    rw [← mul_sub, mul_left_comm]
    exact mul_nonneg (sub_nonneg.mpr ht.2) (alternating n _ (sq_nonneg t))
  have h₁ : Continuous (fun t : ℝ => (r-t)*exp (-(t^2))) := by fun_prop
  have h₂ : Continuous (fun t : ℝ => (r-t)*poly n (t^2)) :=
    (continuous_const.sub continuous_id).mul ((poly_cont _).comp (continuous_id.pow _))
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
    (h₁.intervalIntegrable _ _) (h₂.intervalIntegrable _ _)] at h
  rw [series_int, core]
  linarith only [h]

theorem series_bounds (n : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    core r ∈ Set.Icc (min (series n r) (series (n+1) r))
      (max (series n r) (series (n+1) r)) := by
  have h := series_side n hr
  have k := series_side (n+1) hr
  rw [pow_succ, mul_neg_one, neg_mul, ← mul_neg, neg_sub] at k
  rcases lt_or_gt_of_ne (pow_ne_zero n (show (-1 : ℝ) ≠ 0 by norm_num)) with hn | hn
  · have a := sub_nonpos.mp (nonpos_of_mul_nonneg_right h hn)
    have b := sub_nonpos.mp (nonpos_of_mul_nonneg_right k hn)
    exact ⟨(min_le_right _ _).trans b, a.trans (le_max_left _ _)⟩
  · have a := sub_nonneg.mp (nonneg_of_mul_nonneg_right h hn)
    have b := sub_nonneg.mp (nonneg_of_mul_nonneg_right k hn)
    exact ⟨(min_le_left _ _).trans a, b.trans (le_max_right _ _)⟩

private theorem core_neg (r : ℝ) : core (-r) = core r := by
  have h := intervalIntegral.integral_comp_neg
    (a := 0) (b := r) (fun t : ℝ => (-r - t)*exp (-(t^2)))
  simp only [neg_zero, neg_sub_neg, neg_sq] at h
  have e : (∫ t in (0:ℝ)..r, (t-r)*exp (-(t^2))) =
      -(∫ t in (0:ℝ)..r, (r-t)*exp (-(t^2))) := by
    rw [← intervalIntegral.integral_neg]
    simp_rw [← neg_mul, neg_sub]
  rw [e, intervalIntegral.integral_symm (b := -r)] at h
  rw [core, core, neg_inj.mp h]

/-! ## Real Gaussian integral and the omitted tail -/

open Filter Set
open scoped Topology

private theorem gauss_int : Integrable (fun t : ℝ => exp (-(t^2))) := by
  simpa only [neg_one_mul] using integrable_exp_neg_mul_sq (zero_lt_one : (0:ℝ) < 1)

private theorem moment_int : Integrable (fun t : ℝ => t * exp (-(t^2))) := by
  simpa only [neg_one_mul] using integrable_mul_exp_neg_mul_sq (zero_lt_one : (0:ℝ) < 1)

private theorem moment (r : ℝ) :
    (∫ t in Ioi r, t * exp (-(t^2))) = exp (-(r^2)) / 2 := by
  have tend : Tendsto (fun t : ℝ => exp (-(t^2))) atTop (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_pow_atTop two_ne_zero)
  have lim : Tendsto (fun t : ℝ => -exp (-(t^2))/2) atTop (𝓝 0) := by
    simpa using tend.neg.div_const 2
  have d (t : ℝ) : HasDerivAt (fun u : ℝ => -exp (-(u^2))/2) (t*exp (-(t^2))) t := by
    convert ((hasDerivAt_pow 2 t).neg.exp.neg.div_const 2) using 1
    norm_num
    ring
  rw [integral_Ioi_of_hasDerivAt_of_tendsto' (fun t _ => d t) moment_int.integrableOn lim]
  ring

private theorem shifted_int (r : ℝ) : Integrable (fun t : ℝ => (t-r)*exp (-(t^2))) := by
  simp_rw [sub_mul]
  exact moment_int.sub (gauss_int.const_mul r)

/-- Tail above a threshold r in units of the kernel width, before
dividing by √π. The finite interval can run in either direction. -/
theorem excess_eq (r : ℝ) :
    (∫ t in Ioi r, (t-r)*exp (-(t^2))) = (core r - r*√π) / 2 := by
  have mass : (∫ t in Ioi (0:ℝ), exp (-(t^2))) = √π / 2 := by
    simpa only [neg_one_mul, div_one] using integral_gaussian_Ioi 1
  have base : (∫ t in Ioi (0:ℝ), (t-r)*exp (-(t^2))) = 1/2 - r*(√π/2) := by
    simp_rw [sub_mul]
    rw [integral_sub moment_int.integrableOn ((gauss_int.const_mul r).integrableOn),
      integral_const_mul, mass, moment]
    simp
  have h := shifted_int r
  have lim := intervalIntegral_tendsto_integral_Ioi 0 h.integrableOn tendsto_id
  have k := (intervalIntegral_tendsto_integral_Ioi r h.integrableOn tendsto_id).const_add
    (∫ t in (0:ℝ)..r, (t-r)*exp (-(t^2)))
  have split := tendsto_nhds_unique lim (k.congr (fun t =>
    intervalIntegral.integral_add_adjacent_intervals h.intervalIntegrable h.intervalIntegrable))
  have neg : (∫ t in (0:ℝ)..r, (t-r)*exp (-(t^2))) =
      -(∫ t in (0:ℝ)..r, (r-t)*exp (-(t^2))) := by
    rw [← intervalIntegral.integral_neg]
    simp_rw [← neg_mul, neg_sub]
  rw [base, neg] at split
  rw [core]
  linarith only [split]

/-- Expected positive part above x for density exp(−(y/b)²)/(b√π). -/
def excess (b x : ℝ) := ∫ y in Ioi x, (y-x)*exp (-((y/b)^2)) / (b*√π)

theorem scaled {b : ℝ} (hb : 0 < b) (x : ℝ) :
    excess b x = b/(2*√π)*core (x/b) - x/2 := by
  have sub := integral_comp_mul_left_Ioi
    (fun y => (y-x)*exp (-((y/b)^2)) / (b*√π)) (x/b) hb
  have e (t : ℝ) : (b*t-x)*exp (-((b*t/b)^2)) / (b*√π) =
      (1/√π) * ((t-x/b)*exp (-(t^2))) := by
    rw [mul_div_cancel_left₀ _ hb.ne']
    field_simp
    ring
  simp only [e, mul_div_cancel₀ _ hb.ne', smul_eq_mul] at sub
  rw [integral_const_mul, excess_eq] at sub
  rw [excess, ← mul_inv_cancel_left₀ hb.ne' (∫ y in Ioi x, (y-x)*exp (-((y/b)^2)) / (b*√π)), ← sub]
  field_simp
  ring

/-- Correction for the first of the three hinges of the centered image. -/
theorem negative_threshold {b : ℝ} (hb : 0 < b) (x : ℝ) :
    excess b (-x) = x + excess b x := by
  rw [scaled hb, neg_div, core_neg, scaled hb]
  ring

/-- The two consecutive sums used in the directed Horner calculation
enclose the exact expected excess, even near the cancellation at x/b = 10. -/
theorem excess_bounds {b x : ℝ} (hb : 0 < b) (hx : 0 ≤ x) (n : ℕ) :
    let r := x/b
    let lower := min (series n r) (series (n+1) r)
    let upper := max (series n r) (series (n+1) r)
    excess b x ∈ Icc (b/(2*√π)*lower - x/2) (b/(2*√π)*upper - x/2) := by
  have h := series_bounds n (div_nonneg hx hb.le)
  have scale : 0 ≤ b/(2*√π) := by positivity
  rw [scaled hb]
  exact ⟨sub_le_sub (mul_le_mul_of_nonneg_left h.1 scale) le_rfl,
    sub_le_sub (mul_le_mul_of_nonneg_left h.2 scale) le_rfl⟩

/-- Bound for a tail beginning at ten kernel widths. The same exponential
bounds the folded first moment after multiplying by b/√π for b ≤ 1. -/
theorem tail_factor {r : ℝ} (h : 10 ≤ r) : exp (-(r^2)) ≤ 1/2^140 := by
  have he : (27/10 : ℝ) ≤ exp 1 := le_trans (by norm_num) exp_one_gt_d9.le
  have hh : (2 : ℝ)^140 ≤ exp (r^2) := by
    calc
      _ ≤ (27/10 : ℝ)^100 := by norm_num
      _ ≤ exp 1 ^ 100 := pow_le_pow_left₀ (by norm_num) he _
      _ = exp (100 : ℝ) := by rw [← exp_nat_mul]; norm_num
      _ ≤ _ := exp_le_exp.mpr (by nlinarith)
  rw [exp_neg, ← one_div]
  exact one_div_le_one_div_of_le (by norm_num) hh

theorem excess_tail {b x : ℝ} (hb : 0 < b) (small : b ≤ 1) (hx : 10*b ≤ x) :
    excess b x ∈ Icc 0 (1/2^140) := by
  let r := x/b
  have hr : 10 ≤ r := (le_div_iff₀ hb).mpr hx
  have nn : 0 ≤ r := by linarith
  have ub : (∫ t in Ioi r, (t-r)*exp (-(t^2))) ≤ exp (-(r^2))/2 := by
    rw [← moment r]
    refine setIntegral_mono_on (shifted_int r).integrableOn moment_int.integrableOn
      measurableSet_Ioi fun t _ => ?_
    exact mul_le_mul_of_nonneg_right (sub_le_self _ nn) (exp_pos _).le
  have hp : 1 ≤ √π := by
    rw [one_le_sqrt]
    linarith [Real.pi_gt_three]
  have bound : b/√π ≤ 1 := (div_le_one (by positivity)).mpr (small.trans hp)
  have e : excess b x = b/√π * ∫ t in Ioi r, (t-r)*exp (-(t^2)) := by
    rw [scaled hb, excess_eq]
    unfold r
    field_simp
    ring
  rw [e]
  have pos : 0 ≤ ∫ t in Ioi r, (t-r)*exp (-(t^2)) :=
    setIntegral_nonneg measurableSet_Ioi fun t ht =>
      mul_nonneg (sub_nonneg.mpr (le_of_lt ht)) (exp_pos _).le
  exact ⟨mul_nonneg (by positivity) pos, (mul_le_of_le_one_left pos bound).trans
    (ub.trans (by linarith only [tail_factor hr, (exp_pos (-(r^2))).le]))⟩

private def hinge (b x t : ℝ) := max 0 (b*t-x) * exp (-(t^2))

private theorem hinge_eq {b : ℝ} (hb : 0 < b) (x : ℝ) :
    hinge b x = (Ioi (x/b)).indicator (fun t => b*((t-x/b)*exp (-(t^2)))) := by
  ext t
  by_cases h : x/b < t
  · have pos : 0 < b*t-x := sub_pos.mpr ((div_lt_iff₀' hb).mp h)
    rw [hinge, indicator_of_mem (show t ∈ Ioi (x/b) from h), max_eq_right pos.le, ← mul_assoc, mul_sub,
      mul_div_cancel₀ _ hb.ne']
  · rw [hinge, indicator_of_not_mem (show t ∉ Ioi (x/b) from h), max_eq_left (sub_nonpos.mpr
      ((le_div_iff₀' hb).mp (le_of_not_gt h))), zero_mul]

private theorem hinge_int {b : ℝ} (hb : 0 < b) (x : ℝ) : Integrable (hinge b x) := by
  rw [hinge_eq hb]
  exact ((shifted_int _).const_mul _).indicator measurableSet_Ioi

private theorem hinge_mean {b : ℝ} (hb : 0 < b) (x : ℝ) :
    (∫ t, hinge b x t) / √π = excess b x := by
  rw [hinge_eq hb, integral_indicator measurableSet_Ioi, integral_const_mul, excess_eq,
    scaled hb]
  field_simp
  ring

/-- The difference used for each periodic image, with a = 1/8 in the replay.
The density is for a dimensionless variate t and the displacement is b*t. -/
theorem image {b a : ℝ} (hb : 0 < b) (ha : 0 ≤ a) (m : ℝ) :
    (∫ t : ℝ, max 0 (a - |b*t-m|) * exp (-(t^2))) / √π =
      excess b (m-a) - 2*excess b m + excess b (m+a) := by
  have h (t : ℝ) : max 0 (a - |b*t-m|) * exp (-(t^2)) =
      hinge b (m-a) t - 2*hinge b m t + hinge b (m+a) t := by
    rw [triangle ha]
    unfold hinge
    ring
  simp_rw [h]
  have hm := (hinge_int hb m).const_mul (2:ℝ)
  have hl : Integrable (fun t => hinge b (m-a) t - 2*hinge b m t) :=
    (hinge_int hb (m-a)).sub hm
  rw [integral_add hl (hinge_int hb (m+a)),
    integral_sub (hinge_int hb (m-a)) hm, integral_const_mul, add_div, sub_div,
    mul_div_assoc, hinge_mean hb, hinge_mean hb, hinge_mean hb]

end
end CellsProofs.Tissue.GaussianGap

import CellsProofs.Chemistry.DividedPotential
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Integrals

/-! # Varying the signed increment of the ideal divided potential

Hold the initial amount n (fmol) and the standard-state capacity v (fmol)
fixed. Differentiate in the signed change d (fmol), including zero, along
the straight amount segment. In contrast to changing n at fixed d, the
first and second derivatives weight later points by t and t² respectively.
Their units are pJ/fmol² and pJ/fmol³. -/

namespace CellsProofs.Chemistry.IncrementSensitivity
open Real Set MeasureTheory DividedPotential
open scoped Topology
noncomputable section

private theorem along {n d t : ℝ} (hn : 0 < n) (he : 0 < n + d) (ht : t ∈ Icc (0:ℝ) 1) :
    0 < n + t * d := by
  by_cases h : 0 ≤ d
  · exact add_pos_of_pos_of_nonneg hn (mul_nonneg ht.1 h)
  · nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) (neg_nonneg.mpr (le_of_not_ge h))]

private theorem segment_deriv {n d : ℝ} (he : 0 < n + d) (f g : ℝ → ℝ → ℝ)
    (hf : ∀ z, 0 < n + z → ContinuousOn (f z) (Icc 0 1))
    (hg : ∀ s : Set (ℝ × ℝ), (∀ p ∈ s, 0 < n + p.1 ∧ p.2 ∈ Icc 0 1) →
      ContinuousOn (fun p => g p.1 p.2) s)
    (hd : ∀ z, 0 < n + z → ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun x => f x t) (g z t) z) :
    HasDerivAt (fun z => ∫ t in (0:ℝ)..1, f z t) (∫ t in (0:ℝ)..1, g d t) d := by
  let r := (n + d) / 2
  have hr : 0 < r := half_pos he
  have edge : ∀ z ∈ Icc (d-r) (d+r), 0 < n + z := by
    intro z hz
    dsimp [r] at hz
    linarith [hz.1]
  have incl {z : ℝ} (h : z ∈ Metric.ball d r) : z ∈ Icc (d-r) (d+r) := by
    rw [Metric.mem_ball, Real.dist_eq, abs_lt] at h
    constructor <;> linarith
  let s := Icc (d-r) (d+r) ×ˢ Icc (0:ℝ) 1
  have hc := hg s (fun p hp => ⟨edge _ hp.1, hp.2⟩)
  obtain ⟨M,hM⟩ := (isCompact_Icc.prod isCompact_Icc).exists_bound_of_continuousOn hc
  have gc : ContinuousOn (g d) (Icc 0 1) :=
    hc.comp (f := fun t => (d,t)) (by fun_prop) fun _ ht => ⟨incl (Metric.mem_ball_self hr), ht⟩
  have ints {u : ℝ → ℝ} (hu : ContinuousOn u (Icc 0 1)) : IntegrableOn u (Ioc 0 1) volume :=
    hu.integrableOn_Icc.mono_set Ioc_subset_Icc_self
  simp_rw [intervalIntegral.integral_of_le zero_le_one]
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := f) (F' := g)
    (bound := fun _ => M) hr ?_ (ints (hf d he)) (ints gc).aestronglyMeasurable ?_
    (ints continuousOn_const) ?_).2
  · filter_upwards [lt_mem_nhds (show -n < d by linarith)] with z hz
    exact (ints (hf z (by linarith))).aestronglyMeasurable
  · filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht z hz
    exact hM (z,t) ⟨incl hz, Ioc_subset_Icc_self ht⟩
  · filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht z hz
    exact hd z (edge z (incl hz)) t (Ioc_subset_Icc_self ht)

private def level (rt μ v n d t : ℝ) := μ + rt * log ((n + t * d) / v)
private def first (rt n d t : ℝ) := rt * t / (n + t * d)
private def second (rt n d t : ℝ) := -rt * t ^ 2 / (n + t * d) ^ 2

/-- Segment mean of RT t/(n + td). -/
def incrementSlope (rt n d : ℝ) := ∫ t in (0:ℝ)..1, first rt n d t
/-- Segment mean of −RT t²/(n + td)². -/
def incrementCurvature (rt n d : ℝ) := ∫ t in (0:ℝ)..1, second rt n d t

private theorem level_cont (rt μ : ℝ) {v n d : ℝ} (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    ContinuousOn (level rt μ v n d) (Icc 0 1) := by
  unfold level
  exact continuousOn_const.add (continuousOn_const.mul
    (ContinuousOn.log (by fun_prop) fun _ ht => (div_pos (along hn he ht) hv).ne'))

private theorem first_cont (rt : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n + d) :
    ContinuousOn (first rt n d) (Icc 0 1) := by
  unfold first
  exact ContinuousOn.div (by fun_prop) (by fun_prop) fun _ ht => (along hn he ht).ne'

private theorem second_cont (rt : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n + d) :
    ContinuousOn (second rt n d) (Icc 0 1) := by
  unfold second
  exact ContinuousOn.div (by fun_prop) (by fun_prop) fun _ ht => pow_ne_zero _ (along hn he ht).ne'

/-- Energy change per transferred amount equals the segment mean of the
instantaneous potential, including a withdrawal or no change. -/
theorem potential_mean (rt μ : ℝ) {v n d : ℝ} (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    potential rt μ v d n = ∫ t in (0:ℝ)..1, μ + rt * log ((n + t*d) / v) := by
  by_cases hd : d = 0
  · subst d
    simp [potential, ReleaseEnergy.slope]
  let prim := fun t : ℝ => (ReleaseEnergy.rowEnergy rt v (n + t*d) + μ * (n + t*d)) / d
  have der : ∀ t ∈ uIcc (0:ℝ) 1, HasDerivAt prim (level rt μ v n d t) t := by
    rw [uIcc_of_le zero_le_one]
    intro t ht
    have shift := ((hasDerivAt_id' t).mul_const d).const_add n
    have de := (energy_derivative rt hv (along hn he ht)).comp t shift
    unfold prim level
    convert (de.add (shift.const_mul μ)).div_const d using 1
    field_simp
    ring
  change _ = ∫ t in (0:ℝ)..1, level rt μ v n d t
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt der
    ((level_cont rt μ hv hn he).intervalIntegrable_of_Icc zero_le_one)]
  simp only [prim, one_mul, zero_mul, add_zero, ← sub_div, ← energy_difference]
  exact (mul_div_cancel_right₀ _ hd).symm

/-- Sensitivity when varying d at fixed initial amount. -/
theorem increment_derivative (rt μ : ℝ) {v n d : ℝ} (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    HasDerivAt (fun z => potential rt μ v z n) (incrementSlope rt n d) d := by
  have h : HasDerivAt (fun z => ∫ t in (0:ℝ)..1, level rt μ v n z t) (incrementSlope rt n d) d := by
    apply segment_deriv he (level rt μ v n) (first rt n) (fun _ => level_cont rt μ hv hn)
    · intro s hs
      unfold first
      exact ContinuousOn.div (by fun_prop) (by fun_prop) fun p hp =>
        (along hn (hs p hp).1 (hs p hp).2).ne'
    · intro z hz t ht
      have pos := along hn hz ht
      have shift := (((hasDerivAt_id' z).const_mul t).const_add n).div_const v
      unfold level first
      convert ((shift.log (div_pos pos hv).ne').const_mul rt).const_add μ using 1
      field_simp
  apply h.congr_of_eventuallyEq
  filter_upwards [lt_mem_nhds (show -n < d by linarith)] with z hz
  exact potential_mean rt μ hv hn (by linarith)

/-- Curvature when varying d, with a nonsingular definition at d = 0. -/
theorem slope_derivative (rt : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n + d) :
    HasDerivAt (incrementSlope rt n) (incrementCurvature rt n d) d := by
  apply segment_deriv he (first rt n) (second rt n) (fun _ => first_cont rt hn)
  · intro s hs
    unfold second
    exact ContinuousOn.div (by fun_prop) (by fun_prop) fun p hp =>
      pow_ne_zero _ (along hn (hs p hp).1 (hs p hp).2).ne'
  · intro z hz t ht
    have shift := ((hasDerivAt_id' z).const_mul t).const_add n
    unfold first second
    convert (hasDerivAt_const z (rt*t)).div shift (along hn hz ht).ne' using 1
    ring

theorem increment_second (rt μ : ℝ) {v n d : ℝ} (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    HasDerivAt (deriv (fun z => potential rt μ v z n)) (incrementCurvature rt n d) d := by
  apply (slope_derivative rt hn he).congr_of_eventuallyEq
  filter_upwards [lt_mem_nhds (show -n < d by linarith)] with z hz
  exact (increment_derivative rt μ hv hn (by linarith)).deriv

/-- At a zero-length segment the first two power moments are 1/2 and 1/3. -/
theorem unchanged (rt n : ℝ) :
    incrementSlope rt n 0 = rt / (2*n) ∧ incrementCurvature rt n 0 = -rt / (3*n^2) := by
  simp only [incrementSlope, incrementCurvature, first, second, mul_zero, add_zero,
    intervalIntegral.integral_div, intervalIntegral.integral_const_mul, integral_id, integral_pow]
  rw [intervalIntegral.integral_const_mul rt (fun t => t), integral_id]
  norm_num
  constructor <;> ring

/-- Check against the endpoint chemical potential without differentiating
a numerical log1p approximation. This identity also holds when d vanishes. -/
theorem slope_endpoint (rt μ : ℝ) {v n d : ℝ} (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    incrementSlope rt n d * d + potential rt μ v d n = μ + rt * log ((n+d)/v) := by
  have a := (increment_derivative rt μ hv hn he).mul (hasDerivAt_id' d)
  have shift := (hasDerivAt_id' d).const_add n
  have b := (((energy_derivative rt hv he).comp d shift).add
    (shift.const_mul μ)).sub_const (ReleaseEnergy.rowEnergy rt v n + μ*n)
  have h := a.unique (b.congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun z => energy_difference rt μ v z n))
  linarith

/-- Second endpoint identity. Together these give an algebraic reference
for nonzero d. The zero values instead follow from the moment integrals. -/
theorem curvature_endpoint (rt μ : ℝ) {v n d : ℝ} (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    incrementCurvature rt n d * d + 2 * incrementSlope rt n d = rt / (n+d) := by
  have a := ((slope_derivative rt hn he).mul (hasDerivAt_id' d)).add
    (increment_derivative rt μ hv hn he)
  have h := (((hasDerivAt_id' d).const_add n).div_const v).log (div_pos he hv).ne'
  have b := (h.const_mul rt).const_add μ
  have e : (fun z => incrementSlope rt n z * z + potential rt μ v z n) =ᶠ[𝓝 d]
      (fun z => μ + rt * log ((n+z)/v)) := by
    filter_upwards [lt_mem_nhds (show -n < d by linarith)] with z hz
    exact slope_endpoint rt μ hv hn (by linarith)
  have u := a.unique (b.congr_of_eventuallyEq e)
  have v' : rt * (1 / v / ((n+d)/v)) = rt / (n+d) := by field_simp
  linarith

/-- A larger increment at the same initial amount strictly lowers the slope. -/
theorem slope_order {rt n d e : ℝ} (ht : 0 < rt) (hn : 0 < n) (hd : 0 < n + d) (h : d < e) :
    incrementSlope rt n e < incrementSlope rt n d := by
  have he : 0 < n + e := by linarith
  have cmp (t : ℝ) (h₁ : t ∈ Ioc (0:ℝ) 1) : first rt n e t < first rt n d t :=
    div_lt_div_of_pos_left (mul_pos ht h₁.1) (along hn hd (Ioc_subset_Icc_self h₁))
      (add_lt_add_left (mul_lt_mul_of_pos_left h h₁.1) n)
  exact intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt zero_lt_one
    (first_cont rt hn he) (first_cont rt hn hd) (fun t h₁ => (cmp t h₁).le)
    ⟨1, right_mem_Icc.mpr zero_le_one, cmp 1 ⟨zero_lt_one, le_rfl⟩⟩

/-- At the same time the curvature strictly increases. -/
theorem curvature_order {rt n d e : ℝ} (ht : 0 < rt) (hn : 0 < n) (hd : 0 < n + d) (h : d < e) :
    incrementCurvature rt n d < incrementCurvature rt n e := by
  have he : 0 < n + e := by linarith
  have cmp (t : ℝ) (h₁ : t ∈ Ioc (0:ℝ) 1) : second rt n d t < second rt n e t := by
    have hp := along hn hd (Ioc_subset_Icc_self h₁)
    have hl : n + t*d < n + t*e :=
      add_lt_add_left (mul_lt_mul_of_pos_left h h₁.1) n
    simp only [second, neg_mul, neg_div, neg_lt_neg_iff]
    exact div_lt_div_of_pos_left (mul_pos ht (pow_pos h₁.1 _)) (pow_pos hp _)
      (pow_lt_pow_left₀ hl hp.le (by decide))
  exact intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt zero_lt_one
    (second_cont rt hn hd) (second_cont rt hn he) (fun t h₁ => (cmp t h₁).le)
    ⟨1, right_mem_Icc.mpr zero_le_one, cmp 1 ⟨zero_lt_one, le_rfl⟩⟩

/-- Strict increase and concavity of the divided potential in the change. -/
theorem increment_signs {rt n d : ℝ} (ht : 0 < rt) (hn : 0 < n) (hd : 0 < n + d) :
    0 < incrementSlope rt n d ∧ incrementCurvature rt n d < 0 := by
  have zero : (∫ _ in (0:ℝ)..1, (0:ℝ)) = 0 := by simp
  have a (t : ℝ) (h : t ∈ Ioc (0:ℝ) 1) : 0 < first rt n d t :=
    div_pos (mul_pos ht h.1) (along hn hd (Ioc_subset_Icc_self h))
  have b (t : ℝ) (h : t ∈ Ioc (0:ℝ) 1) : second rt n d t < 0 :=
    div_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (neg_neg_of_pos ht) (pow_pos h.1 _))
      (pow_pos (along hn hd (Ioc_subset_Icc_self h)) _)
  constructor
  · rw [← zero]
    exact intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt zero_lt_one
      continuousOn_const (first_cont rt hn hd) (fun t h => (a t h).le)
      ⟨1, right_mem_Icc.mpr zero_le_one, a 1 ⟨zero_lt_one, le_rfl⟩⟩
  · rw [← zero]
    exact intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt zero_lt_one
      (second_cont rt hn hd) continuousOn_const (fun t h => (b t h).le)
      ⟨1, right_mem_Icc.mpr zero_le_one, b 1 ⟨zero_lt_one, le_rfl⟩⟩

end
end CellsProofs.Chemistry.IncrementSensitivity

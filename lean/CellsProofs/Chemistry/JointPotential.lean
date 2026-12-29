import CellsProofs.Chemistry.IncrementSensitivity
import Mathlib.Analysis.Convex.Deriv

/-! # Joint curvature of an ideal divided chemical potential

Both the starting amount n and its signed increment d can vary. A line in
this plane moves the point n + t d on the integration segment at speed
u + t w. Holding volume, standard potential and temperature fixed, the
negative curvature is an average of squares with a positive weight.

Amounts are in fmol. For a line parameter in fmol the direction (u,w) is
dimensionless and the second derivative is in pJ/fmol³. -/

namespace CellsProofs.Chemistry.JointPotential
open Real Set MeasureTheory DividedPotential IncrementSensitivity
open scoped Topology
noncomputable section

/-- Contract the three entries proved in DividedPotential and
IncrementSensitivity against the direction (u,w). -/
def quadratic (rt n d u w : ℝ) : ℝ :=
  u^2 * (-rt / (n*(n+d))) + (2*u*w) * mixed rt n d + w^2 * incrementCurvature rt n d

/-- Mean squared displacement of the segment. -/
def moment (u w : ℝ) : ℝ := (u + w/2)^2 + w^2/12

private theorem zeroth (rt : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n+d) :
    -rt / (n*(n+d)) = ∫ t in (0:ℝ)..1, -rt / (n+t*d)^2 := by
  have der : ∀ t ∈ uIcc (0:ℝ) 1, HasDerivAt (fun t => -rt*t / (n*(n+t*d)))
      (-rt / (n+t*d)^2) t := by
    rw [uIcc_of_le zero_le_one]
    intro t ht
    have pos := along hn he ht
    have g := (((hasDerivAt_id' t).mul_const d).const_add n).const_mul n
    convert ((hasDerivAt_id' t).const_mul (-rt)).div g (mul_pos hn pos).ne' using 1
    field_simp
    ring
  have c : ContinuousOn (fun t => -rt / (n+t*d)^2) (Icc (0:ℝ) 1) :=
    ContinuousOn.div (by fun_prop) (by fun_prop) fun _ ht => pow_ne_zero _ (along hn he ht).ne'
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt der
    (c.intervalIntegrable_of_Icc zero_le_one)]
  simp

private theorem ratio_cont (rt u w : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n+d) :
    ContinuousOn (fun t => -rt * (u+t*w)^2 / (n+t*d)^2) (Icc (0:ℝ) 1) :=
  ContinuousOn.div (by fun_prop) (by fun_prop) fun _ ht => pow_ne_zero _ (along hn he ht).ne'

/-- The three partials together give a weighted square, including at d = 0. -/
theorem quadratic_mean (rt u w : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n+d) :
    quadratic rt n d u w = ∫ t in (0:ℝ)..1, -rt * (u+t*w)^2 / (n+t*d)^2 := by
  have int (f : ℝ → ℝ) (hf : Continuous f) :
      IntervalIntegrable (fun t => f t / (n+t*d)^2) volume 0 1 :=
    (ContinuousOn.div hf.continuousOn (by fun_prop)
      (fun _ ht => pow_ne_zero _ (along hn he ht).ne')).intervalIntegrable_of_Icc zero_le_one
  have a := (int (fun _ => -rt) continuous_const).const_mul (u^2)
  have b := (int (fun t => -rt*t) (by fun_prop)).const_mul (2*u*w)
  have c := (int (fun t => -rt*t^2) (by fun_prop)).const_mul (w^2)
  unfold quadratic mixed
  rw [zeroth rt hn he]
  change _ + w^2 * (∫ t in (0:ℝ)..1, -rt*t^2 / (n+t*d)^2) = _
  rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
    ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add a b,
    ← intervalIntegral.integral_add (a.add b) c]
  apply intervalIntegral.integral_congr
  intro t _
  ring

theorem moment_integral (u w : ℝ) :
    (∫ t in (0:ℝ)..1, (u+t*w)^2) = moment u w := by
  have der : ∀ t ∈ uIcc (0:ℝ) 1,
      HasDerivAt (fun x => u^2*x + u*w*x^2 + w^2*x^3/3) ((u+t*w)^2) t := by
    intro t _
    have h := hasDerivAt_id' t
    convert (((h.const_mul (u^2)).add ((h.pow 2).const_mul (u*w))).add
      (((h.pow 3).const_mul (w^2)).div_const 3)) using 1
    ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt der
    ((by fun_prop : Continuous (fun x : ℝ => (u+x*w)^2)).intervalIntegrable 0 1)]
  unfold moment
  ring

theorem moment_pos {u w : ℝ} (hne : u ≠ 0 ∨ w ≠ 0) : 0 < moment u w := by
  unfold moment
  by_cases hw : w = 0
  · simpa [hw] using sq_pos_of_ne_zero (hne.resolve_right (not_not.mpr hw))
  · exact add_pos_of_nonneg_of_pos (sq_nonneg _) (div_pos (sq_pos_of_ne_zero hw) (by norm_num))

/-- Both bounds are attained simultaneously at zero change. -/
theorem quadratic_bounds {rt n d : ℝ} (u w : ℝ) (ht : 0 < rt) (hn : 0 < n) (he : 0 < n+d) :
    -rt * moment u w / min n (n+d)^2 ≤ quadratic rt n d u w ∧
    quadratic rt n d u w ≤ -rt * moment u w / max n (n+d)^2 := by
  have edge (t : ℝ) (h : t ∈ Icc (0:ℝ) 1) :
      min n (n+d) ≤ n+t*d ∧ n+t*d ≤ max n (n+d) := by
    rcases le_total 0 d with hd | hd
    · rw [min_eq_left (by linarith : n ≤ n+d), max_eq_right (by linarith : n ≤ n+d)]
      constructor <;> nlinarith [h.1, h.2]
    · rw [min_eq_right (by linarith : n+d ≤ n), max_eq_left (by linarith : n+d ≤ n)]
      constructor <;> nlinarith [h.1, h.2]
  have cmp {a b : ℝ} (t : ℝ) (ha : 0 < a) (hab : a ≤ b) :
      -rt * (u+t*w)^2 / a^2 ≤ -rt * (u+t*w)^2 / b^2 := by
    simp only [neg_mul, neg_div, neg_le_neg_iff]
    exact div_le_div_of_nonneg_left (by positivity) (by positivity) (pow_le_pow_left₀ ha.le hab 2)
  have int (b : ℝ) : IntervalIntegrable (fun t => -rt * (u+t*w)^2 / b^2) volume 0 1 :=
    (by fun_prop : Continuous (fun t : ℝ => -rt * (u+t*w)^2 / b^2)).intervalIntegrable 0 1
  have mid := (ratio_cont rt u w hn he).intervalIntegrable_of_Icc zero_le_one (μ := volume)
  rw [quadratic_mean rt u w hn he, ← moment_integral,
    ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_div,
    ← intervalIntegral.integral_div]
  exact ⟨intervalIntegral.integral_mono_on zero_le_one (int _) mid
      (fun t h => cmp t (lt_min hn he) (edge t h).1),
    intervalIntegral.integral_mono_on zero_le_one mid (int _)
      (fun t h => cmp t (along hn he h) (edge t h).2)⟩

theorem quadratic_neg {rt n d u w : ℝ} (ht : 0 < rt) (hn : 0 < n) (he : 0 < n+d)
    (hne : u ≠ 0 ∨ w ≠ 0) : quadratic rt n d u w < 0 :=
  lt_of_le_of_lt (quadratic_bounds u w ht hn he).2 (div_neg_of_neg_of_pos
    (mul_neg_of_neg_of_pos (neg_neg_of_pos ht) (moment_pos hne)) (pow_pos (lt_max_of_lt_left hn) _))

/-- The endpoints coincide, but a joint perturbation can still move them. -/
theorem quadratic_zero (u w : ℝ) {rt n : ℝ} (ht : 0 < rt) (hn : 0 < n) :
    quadratic rt n 0 u w = -rt * moment u w / n^2 := by
  have h := quadratic_bounds u w ht hn (by simpa : 0 < n + 0)
  simp only [add_zero, min_self, max_self] at h
  exact le_antisymm h.2 h.1

/-- The mixed-sign direction used in the zero-increment regression. -/
theorem opposite_shift {rt n : ℝ} (ht : 0 < rt) (hn : 0 < n) :
    quadratic rt n 0 1 (-3) = -rt / n^2 := by
  rw [quadratic_zero _ _ ht hn]
  norm_num [moment]

private def admissible (n d u w : ℝ) :=
  {x : ℝ | 0 < n+x*u ∧ 0 < n+x*u+(d+x*w)}

private theorem neighborhood {n d u w s : ℝ} (hn : 0 < n+s*u) (he : 0 < n+s*u+(d+s*w)) :
    admissible n d u w ∈ 𝓝 s := by
  have h : IsOpen (admissible n d u w) :=
    (isOpen_lt continuous_const (by fun_prop : Continuous (fun x : ℝ => n+x*u))).inter
      (isOpen_lt continuous_const (by fun_prop : Continuous (fun x : ℝ => n+x*u+(d+x*w))))
  exact h.mem_nhds ⟨hn,he⟩

private def slope (rt n d u w x t : ℝ) :=
  rt * (u+t*w) / (n+x*u+t*(d+x*w))

private theorem move (n d u w t s : ℝ) :
    HasDerivAt (fun x => n+x*u+t*(d+x*w)) (u+t*w) s := by
  have h := hasDerivAt_id' s
  simpa using ((h.mul_const u).const_add n).add (((h.mul_const w).const_add d).const_mul t)

private theorem line_first (rt μ : ℝ) {v n d u w s : ℝ} (hv : 0 < v)
    (hn : 0 < n+s*u) (he : 0 < n+s*u+(d+s*w)) :
    HasDerivAt (fun x => potential rt μ v (d+x*w) (n+x*u))
      (∫ t in (0:ℝ)..1, slope rt n d u w s t) s := by
  let f := fun x t : ℝ => μ + rt * log ((n+x*u+t*(d+x*w))/v)
  have hs := neighborhood hn he
  have h : HasDerivAt (fun x => ∫ t in (0:ℝ)..1, f x t)
      (∫ t in (0:ℝ)..1, slope rt n d u w s t) s := by
    apply mean_deriv hs f (slope rt n d u w)
    · intro x hx
      unfold f
      exact continuousOn_const.add (continuousOn_const.mul
        (ContinuousOn.log (by fun_prop) fun _ ht => (div_pos (along hx.1 hx.2 ht) hv).ne'))
    · intro S hS
      unfold slope
      exact ContinuousOn.div (by fun_prop) (by fun_prop) fun p hp =>
        (along (hS p hp).1.1 (hS p hp).1.2 (hS p hp).2).ne'
    · intro x hx t ht
      have pos := along hx.1 hx.2 ht
      have der := ((move n d u w t x).div_const v).log (div_pos pos hv).ne'
      unfold f slope
      convert (der.const_mul rt).const_add μ using 1
      field_simp
  apply h.congr_of_eventuallyEq
  filter_upwards [hs] with x hx
  exact potential_mean rt μ hv hx.1 hx.2

/-- The quadratic form really is the second derivative on the line.
This includes lines crossing zero change and lines fixing the final stock. -/
theorem line_second (rt μ : ℝ) {v n d u w s : ℝ} (hv : 0 < v)
    (hn : 0 < n+s*u) (he : 0 < n+s*u+(d+s*w)) :
    HasDerivAt (deriv (fun x => potential rt μ v (d+x*w) (n+x*u)))
      (quadratic rt (n+s*u) (d+s*w) u w) s := by
  rw [quadratic_mean rt u w hn he]
  have hs := neighborhood hn he
  let g := fun x t : ℝ => -rt * (u+t*w)^2 / (n+x*u+t*(d+x*w))^2
  have h : HasDerivAt (fun x => ∫ t in (0:ℝ)..1, slope rt n d u w x t)
      (∫ t in (0:ℝ)..1, g s t) s := by
    apply mean_deriv hs (slope rt n d u w) g
    · intro x hx
      unfold slope
      exact ContinuousOn.div (by fun_prop) (by fun_prop) fun _ ht => (along hx.1 hx.2 ht).ne'
    · intro S hS
      unfold g
      exact ContinuousOn.div (by fun_prop) (by fun_prop) fun p hp =>
        pow_ne_zero _ (along (hS p hp).1.1 (hS p hp).1.2 (hS p hp).2).ne'
    · intro x hx t ht
      unfold slope g
      convert (hasDerivAt_const x (rt*(u+t*w))).div (move n d u w t x)
        (along hx.1 hx.2 ht).ne' using 1
      ring
  apply h.congr_of_eventuallyEq
  filter_upwards [hs] with x hx
  exact (line_first rt μ hv hx.1 hx.2).deriv

/-- Strict concavity on the full positive-endpoint domain in (n,d). -/
theorem strict_concavity {rt v : ℝ} (μ : ℝ) (ht : 0 < rt) (hv : 0 < v) :
    StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.1+p.2}
      (fun p => potential rt μ v p.2 p.1) := by
  constructor
  · rintro ⟨n,d⟩ ⟨hn,he⟩ ⟨m,e⟩ ⟨hm,hf⟩ a b ha hb hab
    simp only [mem_setOf_eq, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd,
      smul_eq_mul] at *
    have mix {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : 0 < a*x+b*y := by
      rcases lt_or_eq_of_le ha with h | h
      · exact add_pos_of_pos_of_nonneg (mul_pos h hx) (mul_nonneg hb hy.le)
      · exact add_pos_of_nonneg_of_pos (mul_nonneg ha hx.le) (mul_pos (by linarith) hy)
    exact ⟨mix hn hm, by linarith [mix he hf]⟩
  rintro ⟨n,d⟩ ⟨hn,he⟩ ⟨m,e⟩ ⟨hm,hf⟩ hne a b ha hb hab
  change 0 < n at hn
  change 0 < n+d at he
  change 0 < m at hm
  change 0 < m+e at hf
  have dist : m-n ≠ 0 ∨ e-d ≠ 0 := by
    by_contra! h
    exact hne (Prod.ext (sub_eq_zero.mp h.1).symm (sub_eq_zero.mp h.2).symm)
  have safe (s : ℝ) (hs : s ∈ Icc (0:ℝ) 1) : s ∈ admissible n d (m-n) (e-d) := by
    have h₁ := along (d := m-n) hn (by linarith) hs
    have h₂ := along (d := m+e-(n+d)) he (by linarith) hs
    exact ⟨h₁, by linarith⟩
  let f := fun x : ℝ => potential rt μ v (d+x*(e-d)) (n+x*(m-n))
  have strict : StrictConcaveOn ℝ (Icc 0 1) f := by
    apply strictConcaveOn_of_deriv2_neg' (convex_Icc _ _)
    · exact fun s hs => (line_first rt μ hv (safe s hs).1 (safe s hs).2).continuousAt.continuousWithinAt
    · intro s hs
      have hn' := (safe s hs).1
      have he' := (safe s hs).2
      exact (line_second rt μ hv hn' he').deriv.trans_lt (quadratic_neg ht hn' he' dist)
  have h := strict.2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one)
    zero_ne_one ha hb hab
  have coord (x y : ℝ) : x+b*(y-x) = a*x+b*y := by
    rw [show a = 1-b by linarith]
    ring
  simpa [f, smul_eq_mul, coord] using h

/-- Exact certificate checked on each symmetric two-by-two difference
between a normalized CPU matrix and one of the moment bounds. -/
def nonnegative (a b c : ℝ) : Prop := 0 ≤ a ∧ 0 ≤ c ∧ b^2 ≤ a*c

private theorem test {a b c : ℝ} (h : nonnegative a b c) (u w : ℝ) :
    0 ≤ a*u^2 + 2*b*u*w + c*w^2 := by
  obtain ⟨ha,hc,det⟩ := h
  rcases ha.eq_or_lt with h | h
  · subst a
    have hb : b = 0 := by nlinarith
    simpa [hb] using mul_nonneg hc (sq_nonneg w)
  · apply nonneg_of_mul_nonneg_right _ h
    nlinarith only [sq_nonneg (a*u+b*w), mul_nonneg (sub_nonneg.mpr det) (sq_nonneg w)]

/-- Two determinant tests bound every direction at once. The input
coefficients are entries of the normalized *negative* symmetric Hessian.
The interval [lo,hi] can include a numerical tolerance. -/
theorem certify {a b c lo hi : ℝ}
    (low : nonnegative (a-lo) (b-lo/2) (c-lo/3))
    (high : nonnegative (hi-a) (hi/2-b) (hi/3-c)) (u w : ℝ) :
    lo * moment u w ≤ a*u^2 + 2*b*u*w + c*w^2 ∧
    a*u^2 + 2*b*u*w + c*w^2 ≤ hi * moment u w := by
  unfold moment
  constructor
  · linarith only [test low u w]
  · linarith only [test high u w]

end
end CellsProofs.Chemistry.JointPotential

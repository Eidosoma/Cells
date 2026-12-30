import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Reading a time constant from a discrete discharge (FR-67)

A passive wall with fixed loads gives a midpoint multiplier
(1-x)/(1+x) at x = h/(2τ). Below the sign change, reading the
multiplier as an exact exponential understates τ. Separate that
time discretization effect from discrepancies in measured pressure.
-/

namespace CellsProofs.Tissue.TubeDecay

open Set

/-- Apply Cauchy's mean value theorem to the log decrement minus its
linear part, dividing by the cubic. The intermediate point lies inside
the step, so both endpoint bounds below are strict. -/
theorem remainder {x : ℝ} (hx : 0 < x) (hx1 : x < 1) :
    ∃ y ∈ Ioo 0 x, -Real.log ((1 - x) / (1 + x)) =
      2*x + 2*x^3 / (3*(1-y^2)) := by
  let f (t : ℝ) := Real.log (1 + t) - Real.log (1 - t) - 2*t
  have hp : ∀ t ∈ Icc 0 x, 0 < 1 + t := fun t ht => by linarith [ht.1]
  have hm : ∀ t ∈ Icc 0 x, 0 < 1 - t := fun t ht => by linarith [ht.2]
  have cont : ContinuousOn f (Icc 0 x) :=
    (((continuousOn_const.add continuousOn_id).log (fun t ht => (hp t ht).ne')).sub
      ((continuousOn_const.sub continuousOn_id).log (fun t ht => (hm t ht).ne'))).sub
      (continuousOn_const.mul continuousOn_id)
  have diff : ∀ t ∈ Ioo 0 x, HasDerivAt f (2*t^2 / (1-t^2)) t := by
    intro t ht
    have a := (hp t (Ioo_subset_Icc_self ht)).ne'
    have b := (hm t (Ioo_subset_Icc_self ht)).ne'
    have h := hasDerivAt_id' t
    convert ((((h.const_add 1).log a).sub ((h.const_sub 1).log b)).sub
      (h.const_mul 2)) using 1
    rw [show 1 - t^2 = (1 + t)*(1 - t) by ring]
    field_simp
    ring
  have dc (t : ℝ) : HasDerivAt (fun z : ℝ => z^3) (3*t^2) t := by
    simpa using (hasDerivAt_id' t).pow 3
  obtain ⟨y, hy, e⟩ := exists_ratio_hasDerivAt_eq_ratio_slope _ _ hx cont diff
    _ (fun t => 3*t^2) (continuous_id.pow 3).continuousOn (fun t _ => dc t)
  refine ⟨y, hy, ?_⟩
  dsimp [f] at e
  norm_num at e
  have hy0 := hy.1.ne'
  have den : 0 < 1 - y^2 := by nlinarith [hy.1, hy.2]
  rw [Real.log_div (sub_pos.mpr hx1).ne' (by positivity)]
  field_simp [den.ne'] at e ⊢
  apply mul_right_cancel₀ (pow_ne_zero 2 hy0)
  linarith

/-- The excess fitted decay rate relative to 1/τ is between x²/3
and x²/(3(1−x²)). The same bounds apply to multiple equal steps. -/
theorem rate_bias {x : ℝ} (hx : 0 < x) (hx1 : x < 1) :
    let excess := -Real.log ((1 - x) / (1 + x)) / (2*x) - 1
    x^2 / 3 < excess ∧ excess < x^2 / (3*(1-x^2)) := by
  obtain ⟨y, hy, e⟩ := remainder hx hx1
  have hy0 : 0 < y^2 := pow_pos hy.1 _
  have hyx : y^2 < x^2 := by nlinarith [hy.1, hy.2]
  have hx2 : x^2 < 1 := by nlinarith
  have hp : 0 < 1-y^2 := by linarith
  dsimp only
  rw [e, show (2*x + 2*x^3 / (3*(1-y^2))) / (2*x) - 1 =
    x^2 / (3*(1-y^2)) by field_simp; ring]
  constructor
  · exact div_lt_div_of_pos_left (by positivity) (by positivity) (by linarith)
  · exact div_lt_div_of_pos_left (by positivity) (by linarith) (by linarith)

/-- A fit to two positive endpoints separated by n equal midpoint steps
has the same rate as a one-step fit. Times h and τ use the same unit. -/
theorem endpoint_rate {τ h : ℝ} (ht : 0 < τ) (hh : 0 < h) (hs : h < 2*τ)
    {n : ℕ} (hn : 0 < n) :
    let x := h / (2*τ)
    let f := ((2*τ-h)/(2*τ+h))^n
    x^2 / 3 < τ * (-Real.log f) / (n*h) - 1 ∧
      τ * (-Real.log f) / (n*h) - 1 < x^2 / (3*(1-x^2)) := by
  have pos : 0 < (n : ℝ) := by exact_mod_cast hn
  have hx : h/(2*τ) < 1 := (div_lt_one (by positivity)).mpr hs
  have form : (2*τ-h)/(2*τ+h) = (1-h/(2*τ))/(1+h/(2*τ)) := by
    field_simp
  dsimp only
  rw [Real.log_pow, form]
  convert rate_bias (by positivity) hx using 2 <;> field_simp <;> ring

end CellsProofs.Tissue.TubeDecay

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sign
import Mathlib.Tactic.Ring

/-! # Differentiating an ideal reaction through reversal

F and R are dimensionless logarithms. Standard bias enters R with a plus
sign. The scale is in fmol/s. Over the reals we write expm1 as exp minus one.
At a tie, differentiating two vanishing factors individually can erase the
derivative of their smooth product. -/

namespace CellsProofs.Chemistry.IdealFluxDerivative

open Real
noncomputable section

/-- The standalone rate, including its zero convention. -/
def signed (F R s : ℝ) : ℝ :=
  s * exp (max F R) * (1 - exp (-|F - R|)) * Real.sign (F - R)

/-- The two active expressions of the passive operator. -/
def forward (F R s : ℝ) : ℝ := s * exp F * (1 - exp (R - F))
def reverse (F R s : ℝ) : ℝ := s * exp R * (exp (F - R) - 1)

theorem forward_eq (F R s : ℝ) :
    forward F R s = s * (exp F - exp R) := by
  have h : exp F * exp (R - F) = exp R := by
    rw [← exp_add, add_sub_cancel]
  unfold forward
  rw [mul_assoc, mul_sub, mul_one, h]

theorem reverse_eq (F R s : ℝ) :
    reverse F R s = s * (exp F - exp R) := by
  have h : exp R * exp (F - R) = exp F := by
    rw [← exp_add, add_sub_cancel]
  unfold reverse
  rw [mul_assoc, mul_sub, mul_one, h]

/-- A value identity on both sides and at equality. -/
theorem signed_eq (F R s : ℝ) :
    signed F R s = s * (exp F - exp R) := by
  unfold signed
  rcases lt_trichotomy F R with h | h | h
  · rw [max_eq_right h.le, Real.sign_of_neg (sub_neg.mpr h),
      abs_of_neg (sub_neg.mpr h), neg_neg, ← reverse_eq]
    unfold reverse
    ring
  · subst R
    simp
  · rw [max_eq_left h.le, Real.sign_of_pos (sub_pos.mpr h),
      abs_of_pos (sub_pos.mpr h), neg_sub, mul_one]
    exact forward_eq F R s

/-- Differentiable log inputs along any path. The common scale can vary. -/
theorem signed_tangent {F R s : ℝ → ℝ} {x dF dR ds : ℝ}
    (hf : HasDerivAt F dF x) (hr : HasDerivAt R dR x) (hs : HasDerivAt s ds x) :
    HasDerivAt (fun t => signed (F t) (R t) (s t))
      (ds * (exp (F x) - exp (R x)) + s x * (exp (F x) * dF - exp (R x) * dR)) x := by
  simp only [signed_eq]
  exact hs.mul (hf.exp.sub hr.exp)

/-- Either active branch, chosen even at the tie, has this same derivative. -/
theorem tie_tangent {F R s : ℝ → ℝ} {x dF dR ds : ℝ}
    (hf : HasDerivAt F dF x) (hr : HasDerivAt R dR x) (hs : HasDerivAt s ds x)
    (tie : F x = R x) (pick : ℝ → Prop) [DecidablePred pick] :
    HasDerivAt (fun t => if pick t then forward (F t) (R t) (s t)
        else reverse (F t) (R t) (s t))
      (s x * exp (F x) * (dF - dR)) x := by
  have h := signed_tangent hf hr hs
  rw [← tie, sub_self, mul_zero, zero_add, ← mul_sub, ← mul_assoc] at h
  simpa only [signed_eq, forward_eq, reverse_eq, ite_self] using h

/-- At zero affinity both the magnitude and the sign vanish. Applying a
product rule to the separate factors with any finite assigned tangents
gives zero. We assume no differentiability of sign or absolute value. -/
theorem factor_tangent_at_zero (p dp dm dz : ℝ) :
    let m := 1 - exp (-|(0 : ℝ)|)
    let z := Real.sign 0
    (dp * m + p * dm) * z + p * m * dz = 0 := by simp

/-- A change in affinity has nonzero first-order effect at an active tie. -/
theorem active_tie {F s dF dR : ℝ} (hs : 0 < s) (move : dF ≠ dR) :
    s * exp F * (dF - dR) ≠ 0 :=
  mul_ne_zero (mul_ne_zero hs.ne' (exp_pos F).ne') (sub_ne_zero.mpr move)

/-- Unit stoichiometry A ⇌ B. Vary both activities, dimensionless bias
and common scale along the same path. -/
theorem activity_tangent {a b δ s : ℝ → ℝ} {x da db dδ ds : ℝ}
    (ha : HasDerivAt a da x) (hb : HasDerivAt b db x)
    (hd : HasDerivAt δ dδ x) (hs : HasDerivAt s ds x)
    (pa : 0 < a x) (pb : 0 < b x) :
    HasDerivAt (fun t => signed (log (a t)) (log (b t) + δ t) (s t))
      (ds * (a x - b x * exp (δ x)) +
        s x * (da - (db * exp (δ x) + b x * (exp (δ x) * dδ)))) x := by
  apply (hs.mul (ha.sub (hb.mul hd.exp))).congr_of_eventuallyEq
  filter_upwards [ha.continuousAt.eventually (lt_mem_nhds pa),
    hb.continuousAt.eventually (lt_mem_nhds pb)] with t hat hbt
  rw [signed_eq, exp_add, exp_log hat, exp_log hbt]

/-- The scale column vanishes at equilibrium. The sign of the bias
column follows from placing the bias in the reverse log. -/
theorem equilibrium_columns {a b δ : ℝ} (balanced : a = b * exp δ)
    (s da db dδ ds : ℝ) :
    ds * (a - b * exp δ) + s * (da - (db * exp δ + b * (exp δ * dδ))) =
      s * (da - exp δ * db - a * dδ) := by
  rw [balanced]
  ring

/-- With log-activity inputs the reverse differential includes the
independent perturbation of the bias, even at equilibrium. -/
theorem log_columns {u v δ s : ℝ → ℝ} {x du dv dδ ds : ℝ}
    (hu : HasDerivAt u du x) (hv : HasDerivAt v dv x)
    (hd : HasDerivAt δ dδ x) (hs : HasDerivAt s ds x)
    (tie : u x = v x + δ x) :
    HasDerivAt (fun t => signed (u t) (v t + δ t) (s t))
      (s x * exp (u x) * (du - dv - dδ)) x := by
  have h := signed_tangent hu (hv.add hd) hs
  change HasDerivAt _ (ds * (exp (u x) - exp (v x + δ x)) +
    s x * (exp (u x) * du - exp (v x + δ x) * (dv + dδ))) x at h
  rw [← tie, sub_self, mul_zero, zero_add, ← mul_sub, ← mul_assoc, ← sub_sub] at h
  exact h

/-- A = 2, B = 1, bias = log 2, scale = 3. The two APIs use different
coordinates for the first two inputs. The order is A, B, bias, scale. -/
theorem biased_control (da db dδ ds : ℝ) :
    ds * (2 - 1 * exp (log 2)) +
      3 * (da - (db * exp (log 2) + 1 * (exp (log 2) * dδ))) =
      3 * da - 6 * db - 6 * dδ ∧
    3 * exp (log 2) * (da - db - dδ) = 6 * da - 6 * db - 6 * dδ := by
  rw [exp_log (by norm_num : (0 : ℝ) < 2)]
  constructor <;> ring

end
end CellsProofs.Chemistry.IdealFluxDerivative

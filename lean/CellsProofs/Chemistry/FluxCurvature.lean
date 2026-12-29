import CellsProofs.Chemistry.IdealFluxDerivative

/-! # Second derivatives of a reversible flux

F and R are dimensionless logs and s is the common scale in fmol/s.
The path coordinate is dimensionless. A squared rate is a diagnostic for
differentiation, with units (fmol/s)². It is not a heat rate. -/

namespace CellsProofs.Chemistry.FluxCurvature

open Real IdealFluxDerivative
noncomputable section

/-- Separate a common log shift from a change of affinity. The coefficient
of the difference always uses the smaller log, even at a tie. -/
theorem factored_tangent (F R s dF dR : ℝ) :
    s * (exp F * dF - exp R * dR) =
      signed F R s * (if R ≤ F then dF else dR) +
        s * exp (min F R) * (dF - dR) := by
  rw [signed_eq]
  split
  · rename_i h
    rw [min_eq_right h]
    ring
  · rename_i h
    rw [min_eq_left (le_of_not_ge h)]
    ring

/-- A common offset multiplies the rate, leaving its sign unchanged. -/
theorem common_shift (F R s t : ℝ) :
    signed (F + t) (R + t) s = signed F R s * exp t := by
  simp only [signed_eq, exp_add]
  ring

/-- Both derivatives of the common-shift path equal the rate itself. -/
theorem common_shift_derivatives (F R s : ℝ) :
    let J := fun t => signed (F + t) (R + t) s
    deriv J 0 = signed F R s ∧ deriv (deriv J) 0 = signed F R s := by
  let J := fun t => signed (F + t) (R + t) s
  have h : deriv J = J := by
    funext t
    simp only [J, common_shift]
    exact ((Real.hasDerivAt_exp t).const_mul _).deriv
  change deriv J 0 = _ ∧ deriv (deriv J) 0 = _
  rw [h, h]
  simp [J]

/-- The second derivative along any affine log and scale perturbation.
This statement includes the cross terms from varying the scale. -/
theorem flux_second (F R s dF dR ds : ℝ) :
    let J := fun t => signed (F + t * dF) (R + t * dR) (s + t * ds)
    HasDerivAt (deriv J)
      (2 * ds * (exp F * dF - exp R * dR) +
        s * (exp F * dF ^ 2 - exp R * dR ^ 2)) 0 := by
  let L := fun a d t : ℝ => a + t * d
  have dl (a d t : ℝ) : HasDerivAt (L a d) d t := by
    simpa only [one_mul] using (((hasDerivAt_id' t).mul_const d).const_add a)
  let J := fun t => signed (L F dF t) (L R dR t) (L s ds t)
  have h : deriv J = fun t => ds * (exp (L F dF t) - exp (L R dR t)) +
      L s ds t * (exp (L F dF t) * dF - exp (L R dR t) * dR) :=
    funext fun t => (signed_tangent (dl F dF t) (dl R dR t) (dl s ds t)).deriv
  change HasDerivAt (deriv J) _ 0
  rw [h]
  have hf := (dl F dF 0).exp
  have hr := (dl R dR 0).exp
  convert ((hf.sub hr).const_mul ds).add
    ((dl s ds 0).mul ((hf.mul_const dF).sub (hr.mul_const dR))) using 1
  simp only [L, zero_mul, add_zero]
  ring

/-- The second derivative of a squared scalar residual at an exact root.
Differentiability of the residual is needed only locally. -/
theorem square_at_zero {J : ℝ → ℝ} {x j k : ℝ}
    (smooth : ∀ᶠ t in nhds x, DifferentiableAt ℝ J t)
    (slope : HasDerivAt J j x) (second : HasDerivAt (deriv J) k x)
    (root : J x = 0) :
    HasDerivAt (deriv (fun t => (J t) ^ 2)) (2 * j ^ 2) x := by
  have h := (second.mul slope).add (slope.mul second)
  rw [root, slope.deriv] at h
  convert h.congr_of_eventuallyEq (f₁ := deriv (fun t => (J t) ^ 2)) ?_ using 1
  · ring
  · filter_upwards [smooth] with t ht
    simpa only [pow_two] using (ht.hasDerivAt.mul ht.hasDerivAt).deriv

/-- Squaring a balanced flux cancels the scale component of the first
variation. The remaining curvature is a rank-one quadratic form for s ≠ 0. -/
theorem equilibrium_square (F s dF dR ds : ℝ) :
    let J := fun t => signed (F + t * dF) (F + t * dR) (s + t * ds)
    HasDerivAt (deriv (fun t => (J t) ^ 2))
      (2 * (s * exp F * (dF - dR)) ^ 2) 0 := by
  have dl (a d t : ℝ) : HasDerivAt (fun u => a + u * d) d t := by
    simpa only [one_mul] using (((hasDerivAt_id' t).mul_const d).const_add a)
  have dh (t : ℝ) := signed_tangent (dl F dF t) (dl F dR t) (dl s ds t)
  have slope := dh 0
  simp only [zero_mul, add_zero, sub_self, mul_zero, zero_add, ← mul_sub,
    ← mul_assoc] at slope
  refine square_at_zero (Filter.Eventually.of_forall fun t => (dh t).differentiableAt)
    slope (flux_second F F s dF dR ds) ?_
  simp [signed_eq]

theorem square_null_iff (F s dF dR : ℝ) :
    2 * (s * exp F * (dF - dR)) ^ 2 = 0 ↔ s = 0 ∨ dF = dR := by
  simp [mul_eq_zero, exp_ne_zero, sub_eq_zero]

/-- Polarization recovers the bilinear entry for two independent directions. -/
theorem square_mixed (w d e : ℝ) :
    (2 * (w * (d + e)) ^ 2 - 2 * (w * d) ^ 2 - 2 * (w * e) ^ 2) / 2 =
      2 * w ^ 2 * d * e := by ring

end
end CellsProofs.Chemistry.FluxCurvature

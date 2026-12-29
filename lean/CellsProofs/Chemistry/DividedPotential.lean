import CellsProofs.Chemistry.ReleaseEnergy

/-! # Fixed-increment sensitivity of the ideal chemical potential

n, d and v are the numerical values of the initial amount in fmol, its
signed increment in fmol and the capacity at 1 mM in fmol (equal to the
volume in pL). The constants rt and μ are in pJ/fmol. The derivative
varies n while keeping d, v, rt and μ fixed. -/

namespace CellsProofs.Chemistry.DividedPotential
noncomputable section
open Real ReleaseEnergy

/-- The change in ideal free energy per fmol, extended to zero increment. -/
def potential (rt μ v d n : ℝ) : ℝ := μ + ReleaseEnergy.slope rt v n (n + d)

/-- pJ/fmol². Keeping the logarithms separate avoids forming the ratio
of two amounts that can be very far apart. -/
def sensitivity (rt d n : ℝ) : ℝ :=
  if d = 0 then rt / n else rt * (log (n + d) - log n) / d

theorem energy_difference (rt μ v d n : ℝ) :
    potential rt μ v d n * d =
      (rowEnergy rt v (n + d) + μ * (n + d)) - (rowEnergy rt v n + μ * n) := by
  have h := slope_change rt v n (n + d)
  rw [add_sub_cancel_left] at h
  rw [potential, add_mul, h]
  ring

theorem energy_derivative (rt : ℝ) {v n : ℝ} (hv : 0 < v) (hn : 0 < n) :
    HasDerivAt (rowEnergy rt v) (rt * log (n / v)) n := by
  have h : HasDerivAt ideal (log (n / v)) (n / v) := by
    simpa [ideal] using (hasDerivAt_mul_log (div_pos hn hv).ne').sub (hasDerivAt_id (n / v))
  have g := (hasDerivAt_id' n).div_const v
  convert (h.comp n g).const_mul (rt * v) using 1
  field_simp
  ring

/-- The standard potential and the fixed volume cancel in the derivative.
At d = 0 this is the derivative of the ordinary chemical potential. -/
theorem potential_derivative (rt μ : ℝ) {v n d : ℝ}
    (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    HasDerivAt (potential rt μ v d) (sensitivity rt d n) n := by
  by_cases hd : d = 0
  · subst d
    have h := ((hasDerivAt_id' n).div_const v).log (div_pos hn hv).ne'
    have h₀ : potential rt μ v 0 = fun a => μ + rt * log (a / v) := by
      ext a
      simp [potential, ReleaseEnergy.slope]
    rw [h₀, sensitivity, if_pos rfl]
    convert (h.const_mul rt).const_add μ using 1
    field_simp
  · have shifted := (energy_derivative rt hv he).comp n ((hasDerivAt_id' n).add_const d)
    have h := ((shifted.sub (energy_derivative rt hv hn)).div_const d).const_add μ
    have form : potential rt μ v d = fun a =>
        μ + (rowEnergy rt v (a + d) - rowEnergy rt v a) / d := by
      ext a
      have ne : a ≠ a + d := by simpa using hd
      simp [potential, ReleaseEnergy.slope, ne]
    rw [form, sensitivity, if_neg hd]
    convert h using 1
    rw [log_div he.ne' hv.ne', log_div hn.ne' hv.ne']
    ring

/-- Equivalent expression where the engine uses log1p. -/
theorem log_increment (rt : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n + d) (hd : d ≠ 0) :
    sensitivity rt d n = rt * log (1 + d / n) / d := by
  rw [sensitivity, if_neg hd, ← log_div he.ne' hn.ne', add_div, div_self hn.ne']

/-- Sensitivity is strictly positive at positive temperature, including
for a withdrawal that leaves positive stock. -/
theorem sensitivity_pos {rt n d : ℝ} (hr : 0 < rt) (hn : 0 < n) (he : 0 < n + d) :
    0 < sensitivity rt d n := by
  by_cases hd : d = 0
  · rw [sensitivity, if_pos hd]
    exact div_pos hr hn
  rw [sensitivity, if_neg hd]
  rcases lt_or_gt_of_ne hd with hm | hp
  · have h := log_lt_log he (add_lt_of_neg_right n hm)
    exact div_pos_of_neg_of_neg (mul_neg_of_pos_of_neg hr (sub_neg.mpr h)) hm
  · have h := log_lt_log hn (lt_add_of_pos_right n hp)
    exact div_pos (mul_pos hr (sub_pos.mpr h)) hp

/-- At positive temperature the slope decreases as the starting amount
increases. This formula includes an unchanged row. -/
theorem sensitivity_derivative (rt : ℝ) {n d : ℝ} (hn : 0 < n) (he : 0 < n + d) :
    HasDerivAt (sensitivity rt d) (-rt / (n * (n + d))) n := by
  by_cases hd : d = 0
  · subst d
    have form : sensitivity rt 0 = fun a => rt * a⁻¹ := by
      ext a
      simp [sensitivity, div_eq_mul_inv]
    rw [form, add_zero]
    convert (hasDerivAt_inv hn.ne').const_mul rt using 1
    rw [sq]
    ring
  · have form : sensitivity rt d = fun a => rt * (log (a + d) - log a) / d := by
      ext a
      simp [sensitivity, hd]
    have g := ((hasDerivAt_id' n).add_const d).log he.ne'
    rw [form]
    convert ((g.sub (hasDerivAt_log hn.ne')).const_mul rt).div_const d using 1
    field_simp
    ring

/-- Curvature in pJ/fmol³ at fixed signed increment. The starting and
ending amounts must both be positive on a neighborhood of n. -/
theorem potential_second (rt μ : ℝ) {v n d : ℝ}
    (hv : 0 < v) (hn : 0 < n) (he : 0 < n + d) :
    HasDerivAt (deriv (potential rt μ v d)) (-rt / (n * (n + d))) n := by
  apply (sensitivity_derivative rt hn he).congr_of_eventuallyEq
  filter_upwards [lt_mem_nhds hn, lt_mem_nhds (show -d < n by linarith)] with a ha hb
  exact (potential_derivative rt μ hv ha (show 0 < a + d by linarith)).deriv

/-- Changing the scale of all amounts and the volume keeps concentrations
and the potential fixed, even for an unchanged row. -/
theorem scale_potential (rt μ v d n : ℝ) {s : ℝ} (hs : 0 < s) :
    potential rt μ (s * v) (s * d) (s * n) = potential rt μ v d n := by
  have scale (a : ℝ) : rowEnergy rt (s * v) (s * a) = s * rowEnergy rt v a := by
    rw [rowEnergy, mul_div_mul_left _ _ hs.ne', rowEnergy]
    ring
  simp only [potential, ReleaseEnergy.slope, ← mul_add, mul_right_inj' hs.ne',
    mul_div_mul_left _ _ hs.ne', scale]
  split
  · rfl
  · rw [← mul_sub, ← mul_sub, mul_div_mul_left _ _ hs.ne']

/-- At fixed endpoint concentrations, multiplying the slope by the same
scale recovers the original sensitivity. -/
theorem scale_sensitivity (rt : ℝ) {n d s : ℝ} (hn : 0 < n) (he : 0 < n + d)
    (hs : 0 < s) :
    s * sensitivity rt (s * d) (s * n) = sensitivity rt d n := by
  by_cases hd : d = 0
  · simp only [hd, mul_zero, sensitivity, if_true]
    field_simp
    ring
  · rw [sensitivity, if_neg (mul_ne_zero hs.ne' hd), ← mul_add, log_mul hs.ne' he.ne',
      log_mul hs.ne' hn.ne', add_sub_add_left_eq_sub, sensitivity, if_neg hd]
    field_simp
    ring

end
end CellsProofs.Chemistry.DividedPotential

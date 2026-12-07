import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Complex.Trigonometric
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The two manufactured electroneutral cycle laws import from endpoint P to N.
The products use free concentrations in the same units on both sides.
`capacity` includes availability. The engine admits log(N/P) ≤ 80. -/

namespace CellsProofs.Transport.ReversibleSymport

noncomputable def rate (capacity p n : ℝ) : ℝ := capacity * ((p - n) / (p + n))

private theorem tanh_neg_half (x : ℝ) :
    Real.tanh (-(x / 2)) = (1 - Real.exp x) / (1 + Real.exp x) := by
  let u := Real.exp (x / 2)
  have hu : 0 < u := Real.exp_pos _
  have hx : Real.exp x = u * u := by
    change Real.exp x = Real.exp (x / 2) * Real.exp (x / 2)
    rw [← Real.exp_add]
    congr 1
    ring
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, neg_neg, Real.exp_neg, hx]
  change ((u⁻¹ - u) / 2) / ((u⁻¹ + u) / 2) = (1 - u * u) / (1 + u * u)
  apply (div_eq_div_iff (by positivity) (by positivity)).mpr
  field_simp

theorem rate_eq_tanh {p n : ℝ} (hp : 0 < p) (hn : 0 < n) (capacity : ℝ) :
    rate capacity p n = capacity * Real.tanh (-(Real.log (n / p) / 2)) := by
  rw [rate, tanh_neg_half, Real.exp_log (div_pos hn hp)]
  congr 1
  apply (div_eq_div_iff (by positivity) (by positivity)).mpr
  field_simp

theorem stall_iff {capacity p n : ℝ} (hc : 0 < capacity) (hp : 0 < p) (hn : 0 < n) :
    rate capacity p n = 0 ↔ p = n := by
  simp [rate, hc.ne', (add_pos hp hn).ne', sub_eq_zero]

theorem import_iff {capacity p n : ℝ} (hc : 0 < capacity) (hp : 0 < p) (hn : 0 < n) :
    0 < rate capacity p n ↔ n < p := by
  rw [rate, mul_pos_iff_of_pos_left hc, div_pos_iff_of_pos_right (add_pos hp hn), sub_pos]

theorem capacity_bound {capacity p n : ℝ} (hc : 0 ≤ capacity) (hp : 0 < p) (hn : 0 < n) :
    |rate capacity p n| ≤ capacity := by
  rw [rate, abs_mul, abs_of_nonneg hc, abs_div, abs_of_pos (add_pos hp hn)]
  calc
    capacity * (|p - n| / (p + n)) ≤ capacity * 1 := by
      apply mul_le_mul_of_nonneg_left _ hc
      exact (div_le_one (add_pos hp hn)).mpr (abs_le.mpr ⟨by linarith, by linarith⟩)
    _ = capacity := mul_one capacity

/-- Heat divided by the positive thermal energy per mole. -/
theorem heat_nonneg {capacity p n : ℝ} (hc : 0 ≤ capacity) (hp : 0 < p) (hn : 0 < n) :
    0 ≤ rate capacity p n * (-Real.log (n / p)) := by
  rw [rate, Real.log_div hn.ne' hp.ne', neg_sub]
  rcases le_total n p with h | h
  · exact mul_nonneg (mul_nonneg hc (div_nonneg (sub_nonneg.mpr h) (add_pos hp hn).le))
      (sub_nonneg.mpr (Real.log_le_log hn h))
  · exact mul_nonneg_of_nonpos_of_nonpos
      (mul_nonpos_of_nonneg_of_nonpos hc (div_nonpos_of_nonpos_of_nonneg
        (sub_nonpos.mpr h) (add_pos hp hn).le)) (sub_nonpos.mpr (Real.log_le_log hp h))

/-- Dimensionless free energy of a cation/anion cycle at its declared integer counts. -/
theorem salt_affinity {cn an cp ap : ℝ} (hcn : 0 < cn) (han : 0 < an)
    (hcp : 0 < cp) (hap : 0 < ap) (cations anions : ℕ) :
    Real.log ((cn ^ cations * an ^ anions) / (cp ^ cations * ap ^ anions)) =
      cations * Real.log (cn / cp) + anions * Real.log (an / ap) := by
  simp [Real.log_div, Real.log_mul, Real.log_pow, hcn.ne', han.ne', hcp.ne', hap.ne']
  ring

/-- Dimensionless free energy of the 1 sodium, 1 potassium, 2 anion cycle. -/
theorem nkcc_affinity {naN kN aN naP kP aP : ℝ} (hn : 0 < naN) (hk : 0 < kN)
    (ha : 0 < aN) (hn' : 0 < naP) (hk' : 0 < kP) (ha' : 0 < aP) :
    Real.log ((naN * kN * aN ^ 2) / (naP * kP * aP ^ 2)) =
      Real.log (naN / naP) + Real.log (kN / kP) + 2 * Real.log (aN / aP) := by
  simp [Real.log_div, Real.log_mul, Real.log_pow, hn.ne', hk.ne', ha.ne', hn'.ne', hk'.ne', ha'.ne']
  ring

end CellsProofs.Transport.ReversibleSymport

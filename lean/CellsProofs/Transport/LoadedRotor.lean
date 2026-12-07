import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The overdamped rotary step (FR-61/62). Rates are cycles per second of one
rotor. At rate `j`, the load in units of kBT per cycle is `w₀ + r * j`. -/

namespace CellsProofs.Transport.LoadedRotor

noncomputable section

/-- `b` is the unloaded forward prefactor, `x` the unloaded affinity and
`s` the share of the load applied to the forward rate. -/
def netRate (b x w₀ r s j : ℝ) : ℝ :=
  let w := w₀ + r * j
  b * Real.exp (-s * w) - b * Real.exp (x + (1 - s) * w)

/-- The engine obtains the reverse rate from the forward rate and the loaded affinity. -/
theorem reverse_rate (b x s w : ℝ) :
    b * Real.exp (-s * w) * Real.exp (x + w) = b * Real.exp (x + (1 - s) * w) := by
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

def residual (b x w₀ r s j : ℝ) : ℝ := j - netRate b x w₀ r s j

/-- Drag decreases the forward contribution and increases the reverse one. -/
theorem netRate_antitone {b r s : ℝ} (hb : 0 ≤ b) (hr : 0 ≤ r)
    (hs : 0 ≤ s) (hs₁ : s ≤ 1) (x w₀ : ℝ) : Antitone (netRate b x w₀ r s) := by
  intro i j hij
  have hw := add_le_add_left (mul_le_mul_of_nonneg_left hij hr) w₀
  exact sub_le_sub
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (mul_le_mul_of_nonpos_left hw (neg_nonpos.mpr hs))) hb)
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr
      (add_le_add_left (mul_le_mul_of_nonneg_left hw (sub_nonneg.mpr hs₁)) x)) hb)

theorem residual_growth {b r s : ℝ} (hb : 0 ≤ b) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (hs₁ : s ≤ 1) (x w₀ : ℝ) {i j : ℝ} (hij : i ≤ j) :
    j - i ≤ residual b x w₀ r s j - residual b x w₀ r s i := by
  have h := netRate_antitone hb hr hs hs₁ x w₀ hij
  unfold residual
  linarith

/-- An exact residual in cycles/s bounds the absolute rate error in the same units. -/
theorem rate_error_le_residual {b r s : ℝ} (hb : 0 ≤ b) (hr : 0 ≤ r)
    (hs : 0 ≤ s) (hs₁ : s ≤ 1) (x w₀ : ℝ) {root : ℝ}
    (hz : residual b x w₀ r s root = 0) (j : ℝ) :
    |j - root| ≤ |residual b x w₀ r s j| := by
  rcases le_total root j with h | h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    have hg := residual_growth hb hr hs hs₁ x w₀ h
    linarith [le_abs_self (residual b x w₀ r s j)]
  · rw [abs_of_nonpos (sub_nonpos.mpr h)]
    have hg := residual_growth hb hr hs hs₁ x w₀ h
    linarith [neg_le_abs (residual b x w₀ r s j)]

/-- The zero lies between zero and the rate computed without drag. Both
turning directions, stall, zero drag, and either endpoint load share are admitted. -/
theorem exists_rate_in_bracket {b r s : ℝ} (hb : 0 ≤ b) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (hs₁ : s ≤ 1) (x w₀ : ℝ) :
    ∃ j ∈ Set.uIcc 0 (netRate b x w₀ r s 0), residual b x w₀ r s j = 0 := by
  let free := netRate b x w₀ r s 0
  let f := residual b x w₀ r s
  have h₀ : f 0 = -free := by simp [f, free, residual]
  have hl := residual_growth hb hr hs hs₁ x w₀ (min_le_left 0 free)
  have hh := residual_growth hb hr hs hs₁ x w₀ (le_max_left 0 free)
  change 0 - min 0 free ≤ f 0 - f (min 0 free) at hl
  change max 0 free - 0 ≤ f (max 0 free) - f 0 at hh
  have hlo : f (min 0 free) ≤ 0 := by linarith [min_le_right 0 free]
  have hhi : 0 ≤ f (max 0 free) := by linarith [le_max_right 0 free]
  have hc : Continuous f := by
    change Continuous (fun j => residual b x w₀ r s j)
    unfold residual netRate
    fun_prop
  exact intermediate_value_Icc
    ((min_le_left 0 free).trans (le_max_left 0 free)) hc.continuousOn ⟨hlo, hhi⟩

theorem existsUnique_rate {b r s : ℝ} (hb : 0 ≤ b) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (hs₁ : s ≤ 1) (x w₀ : ℝ) : ∃! j, residual b x w₀ r s j = 0 := by
  obtain ⟨j, _, hj⟩ := exists_rate_in_bracket hb hr hs hs₁ x w₀
  refine ⟨j, hj, ?_⟩
  intro k hk
  have he := rate_error_le_residual hb hr hs hs₁ x w₀ hj k
  exact sub_eq_zero.mp (by simpa [hk] using he)

/-- Work per turned step in units of kBT is minus the applied torque term
plus the viscous term. Multiplying by signed cycles/s recovers drag power
after adding external power. Scale includes rotor count and pN·nm to pJ. -/
theorem turned_power_balance {thermal : ℝ} (ht : 0 < thermal)
    (scale angle rate drag torque : ℝ) :
    scale * rate * thermal *
      (-angle * torque / thermal + angle ^ 2 * drag / thermal * rate) +
      scale * torque * (angle * rate) = scale * drag * (angle * rate) ^ 2 := by
  field_simp [ht.ne']
  ring

/-- Trapezoid booking for two endpoint powers in pJ/s and a step in seconds. -/
def trapezoid (dt first last : ℝ) : ℝ := dt * ((first + last) / 2)

/-- Using the same endpoints for both works and the heat preserves their
balance even when the speed or applied torque changes sign during the step. -/
theorem trapezoid_work_heat (dt p₀ p₁ x₀ x₁ q₀ q₁ : ℝ)
    (start : p₀ + x₀ = q₀) (finish : p₁ + x₁ = q₁) :
    trapezoid dt p₀ p₁ + trapezoid dt x₀ x₁ = trapezoid dt q₀ q₁ := by
  rw [← start, ← finish]
  unfold trapezoid
  ring

theorem trapezoid_drag_nonneg {dt scale drag : ℝ} (ht : 0 ≤ dt)
    (hs : 0 ≤ scale) (hg : 0 ≤ drag) (u v : ℝ) :
    0 ≤ trapezoid dt (scale * drag * u ^ 2) (scale * drag * v ^ 2) := by
  unfold trapezoid
  positivity

/-- For positive duration, rotor count and drag, equal and opposite speeds
still book heat. A zero increment requires stall at both sampled endpoints. -/
theorem trapezoid_drag_zero_iff {dt scale drag : ℝ} (ht : 0 < dt)
    (hs : 0 < scale) (hg : 0 < drag) (u v : ℝ) :
    trapezoid dt (scale * drag * u ^ 2) (scale * drag * v ^ 2) = 0 ↔ u = 0 ∧ v = 0 := by
  have factor : trapezoid dt (scale * drag * u ^ 2) (scale * drag * v ^ 2) =
      dt * scale * drag / 2 * (u ^ 2 + v ^ 2) := by unfold trapezoid; ring
  rw [factor]
  constructor
  · intro h
    have hp : 0 < dt * scale * drag / 2 := by positivity
    have hz := (mul_eq_zero.mp h).resolve_left hp.ne'
    exact ⟨(sq_eq_zero_iff).mp (by linarith [sq_nonneg u, sq_nonneg v]),
      (sq_eq_zero_iff).mp (by linarith [sq_nonneg u, sq_nonneg v])⟩
  · rintro ⟨rfl, rfl⟩
    simp

end

end CellsProofs.Transport.LoadedRotor

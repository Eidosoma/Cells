import CellsProofs.Chemistry.HillProduct
import CellsProofs.Chemistry.SensorPrecision

/-! # Reading a constant source between reaction halves

In the 1 pL fixture a dose in fmol has the same numerical value as the
increase in concentration in mM. The starting concentration s is also the
half-saturation. No assumption about the subsequent ion flux is needed.
-/

namespace CellsProofs.Chemistry.SupplyRead

noncomputable section

/-- One enabled activating read with unit exponent and no basal term. -/
def gate (s x : ℝ) : ℝ :=
  Real.exp (HillProduct.logRead ⟨.activation, Real.log s, 1⟩ (Real.log x))

theorem gate_eq {s x : ℝ} (hs : 0 < s) (hx : 0 < x) :
    gate s x = x / (s + x) := by
  unfold gate
  rw [← HillProduct.positive_concentration _ hx]
  simp only [HillProduct.concentrationFactor, Real.exp_log hs, Real.rpow_one]
  field_simp

/-- A constant source 4 k s acts for 1/16 s before transport. Its gate
equals the preloaded gate. Dropping the dose costs k / (2 (8 + k)) in
absolute availability at every positive scale. -/
theorem midpoint {s k : ℝ} (hs : 0 < s) (hk : 0 ≤ k) :
    let j := 4 * k * s
    let d := (1 : ℝ) / 16 * (j + j + 4 * j) / 6
    gate s (s + d) = gate s (s * (1 + k / 4)) ∧
    gate s (s + d) = (4 + k) / (8 + k) ∧
    gate s (s + d) - gate s s = k / (2 * (8 + k)) := by
  have dose := (SensorPrecision.scheduled_supply hs k).2.2.1
  dsimp only at dose ⊢
  rw [(div_eq_iff hs.ne').mp dose, show s + k / 4 * s = s * (1 + k / 4) by ring]
  refine ⟨rfl, ?_⟩
  rw [gate_eq hs (by positivity), gate_eq hs hs]
  constructor <;> field_simp <;> ring

/-- A small relative error in a nonnegative half dose can cause at most
half that much absolute gate error. The estimate has no absolute amount
floor, even when both doses are smaller than the least normal double. -/
theorem dose_error {s d e ε : ℝ} (hs : 0 < s) (hd : 0 ≤ d) (he : 0 ≤ e)
    (hε : 0 ≤ ε) (herr : |d - e| ≤ ε * max d e) :
    |gate s (s + d) - gate s (s + e)| ≤ ε / 2 := by
  have hden : 2 * s * max d e ≤ (2 * s + d) * (2 * s + e) := by
    rcases le_total d e with h | h
    · rw [max_eq_right h]
      exact mul_le_mul (by linarith) (by linarith) he (by positivity)
    · rw [max_eq_left h, mul_comm (2 * s)]
      exact mul_le_mul (by linarith) (by linarith) (by positivity) (by positivity)
  have diff : gate s (s + d) - gate s (s + e) =
      s * (d - e) / ((2 * s + d) * (2 * s + e)) := by
    rw [gate_eq hs (by positivity), gate_eq hs (by positivity)]
    field_simp
    ring
  have hp : 0 < (2 * s + d) * (2 * s + e) := by positivity
  rw [diff, abs_div, abs_mul, abs_of_pos hs, abs_of_pos hp, div_le_iff₀ hp]
  calc
    _ ≤ s * (ε * max d e) := mul_le_mul_of_nonneg_left herr hs.le
    _ = ε / 2 * (2 * s * max d e) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hden (by positivity)

end
end CellsProofs.Chemistry.SupplyRead

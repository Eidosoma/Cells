import CellsProofs.Transport.ATPCycle
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A maintained ATP pool drives one cargo from N to P. The fuel term is the
hydrolysis free energy divided by RT at N. Voltage ψ is F(V_N − V_P)/(RT).
An enabled cycle has positive capacity, availability and saturation. -/

namespace CellsProofs.Transport.ATPCargo

open CellsProofs.Transport.ATPCycle

noncomputable section

/-- Dimensionless stall voltage for n cargo molecules of nonzero valence z per ATP. -/
def stallVoltage (fuel n z logRatio : ℝ) : ℝ := (logRatio + fuel / n) / z

theorem drive_from_concentrations {cN cP : ℝ} (hN : 0 < cN) (hP : 0 < cP)
    (fuel n z ψ : ℝ) :
    deltaG fuel n z (Real.log (cP / cN)) ψ =
      fuel + n * (Real.log cP - Real.log cN) - n * z * ψ := by
  rw [deltaG, Real.log_div hP.ne' hN.ne']
  ring

theorem drive_relative_to_stall {n z : ℝ} (hn : n ≠ 0) (hz : z ≠ 0)
    (fuel logRatio ψ : ℝ) :
    deltaG fuel n z logRatio ψ = -(n * (z * (ψ - stallVoltage fuel n z logRatio))) := by
  unfold deltaG stallVoltage
  field_simp [hn, hz]
  ring

theorem charged_stall_iff {n z : ℝ} (hn : n ≠ 0) (hz : z ≠ 0)
    (logForward fuel logRatio ψ : ℝ) :
    flux true logForward (deltaG fuel n z logRatio ψ) = 0 ↔
      ψ = stallVoltage fuel n z logRatio := by
  rw [stall_iff, drive_relative_to_stall hn hz, neg_eq_zero, mul_eq_zero,
    or_iff_right hn, mul_eq_zero, or_iff_right hz, sub_eq_zero]

/-- The sign of z reverses which side of stall transports cargo forward. -/
theorem charged_forward_iff {n z : ℝ} (hn : 0 < n) (hz : z ≠ 0)
    (logForward fuel logRatio ψ : ℝ) :
    0 < flux true logForward (deltaG fuel n z logRatio ψ) ↔
      0 < z * (ψ - stallVoltage fuel n z logRatio) := by
  rw [forward_iff, drive_relative_to_stall hn.ne' hz, neg_lt_zero, mul_pos_iff_of_pos_left hn]

theorem fuel_shift {n z : ℝ} (hn : n ≠ 0) (hz : z ≠ 0) (fuel change logRatio : ℝ) :
    stallVoltage (fuel + change) n z logRatio - stallVoltage fuel n z logRatio = change / (n * z) := by
  unfold stallVoltage
  field_simp [hn, hz]

theorem neutral_stall_iff (logForward fuel n logRatio ψ : ℝ) :
    flux true logForward (deltaG fuel n 0 logRatio ψ) = 0 ↔ fuel + n * logRatio = 0 := by
  rw [neutral_voltage_independent, stall_iff]

end
end CellsProofs.Transport.ATPCargo

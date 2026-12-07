import CellsProofs.Transport.ATPCycle
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A forward exchanger cycle brings three Na⁺ into the N end and exports one
Ca²⁺ to P. Voltage is N minus P. Concentrations are free and in the same units
at both ends. An active cycle has a positive forward scale. -/

namespace CellsProofs.Transport.SodiumCalciumExchange

open CellsProofs.Transport.ATPCycle

noncomputable section

/-- Cycle free energy divided by RT, with ψ = F(V_N − V_P)/(RT). -/
def drive (naN naP caN caP ψ : ℝ) : ℝ :=
  3 * (Real.log naN - Real.log naP) - (Real.log caN - Real.log caP) + ψ

/-- Three sodium Nernst potentials minus two calcium Nernst potentials.
The thermal voltage RT/F and the result use the same voltage unit. -/
def reversal (thermal naN naP caN caP : ℝ) : ℝ :=
  3 * (thermal * Real.log (naP / naN)) - 2 * (thermal / 2 * Real.log (caP / caN))

/-- The log of the available capacity, the half-saturation scales and their
denominator contribute the same offset to both one-way log rates. -/
theorem symmetric_barrier_rate (common naN naP caN caP ψ : ℝ) :
    flux true (common + 3 * Real.log naP + Real.log caN - ψ / 2) (drive naN naP caN caP ψ) =
      Real.exp (common + 3 * Real.log naP + Real.log caN - ψ / 2) -
      Real.exp (common + 3 * Real.log naN + Real.log caP + ψ / 2) := by
  have h : common + 3 * Real.log naP + Real.log caN - ψ / 2 + drive naN naP caN caP ψ =
      common + 3 * Real.log naN + Real.log caP + ψ / 2 := by
    unfold drive
    ring
  rw [flux_eq_mass_action, mul_sub, mul_one, ← Real.exp_add, h]

theorem drive_relative_to_reversal {thermal naN naP caN caP : ℝ}
    (ht : 0 < thermal) (hi : 0 < naN) (ho : 0 < naP) (hc : 0 < caN) (hd : 0 < caP) (v : ℝ) :
    drive naN naP caN caP (v / thermal) = (v - reversal thermal naN naP caN caP) / thermal := by
  rw [drive, reversal, Real.log_div ho.ne' hi.ne', Real.log_div hd.ne' hc.ne']
  field_simp
  ring

theorem active_stall_iff {thermal naN naP caN caP : ℝ} (ht : 0 < thermal)
    (hi : 0 < naN) (ho : 0 < naP) (hc : 0 < caN) (hd : 0 < caP) (v logForward : ℝ) :
    flux true logForward (drive naN naP caN caP (v / thermal)) = 0 ↔
      v = reversal thermal naN naP caN caP := by
  rw [stall_iff, drive_relative_to_reversal ht hi ho hc hd, div_eq_zero_iff,
    or_iff_left ht.ne', sub_eq_zero]

theorem calcium_export_iff {thermal naN naP caN caP : ℝ} (ht : 0 < thermal)
    (hi : 0 < naN) (ho : 0 < naP) (hc : 0 < caN) (hd : 0 < caP) (v logForward : ℝ) :
    0 < flux true logForward (drive naN naP caN caP (v / thermal)) ↔
      v < reversal thermal naN naP caN caP := by
  rw [forward_iff, drive_relative_to_reversal ht hi ho hc hd, div_lt_iff₀ ht, zero_mul, sub_neg]

/-- At fixed extracellular sodium and both calcium concentrations, changing
intracellular sodium by a factor shifts the reversal by −3 (RT/F) log(factor). -/
theorem internal_sodium_shift {factor naN naP : ℝ} (hf : 0 < factor) (hi : 0 < naN)
    (ho : 0 < naP) (thermal caN caP : ℝ) :
    reversal thermal (factor * naN) naP caN caP - reversal thermal naN naP caN caP =
      -3 * thermal * Real.log factor := by
  simp only [reversal, Real.log_div ho.ne' (mul_pos hf hi).ne', Real.log_div ho.ne' hi.ne',
    Real.log_mul hf.ne' hi.ne']
  ring

/-- Inward elementary-charge equivalents per second, from the two ion flows. -/
theorem inward_charge (j : ℝ) : 3 * j + 2 * (-j) = j := by ring

end
end CellsProofs.Transport.SodiumCalciumExchange

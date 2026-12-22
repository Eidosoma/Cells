import CellsProofs.Chemistry.ATPSynthase

/-! # From the ATP synthase cycle to voltage and pH clamps

Use free concentrations in one unit, and a common reference c₀. Voltage V is
N minus P, β = F/(RT) is in inverse volts, and ΔpH is pH_N minus pH_P.
The catalytic N-side proton concentration stays fixed when varying ΔpH.
-/

namespace CellsProofs.Chemistry.ATPSynthase

/-- An exact alternative to multiplying very small or large activities before
taking their logarithm. The scalar proton at N contributes to the ATP load. -/
theorem log_reaction_quotient {atp water adp pi hN c₀ : ℝ}
    (ht : 0 < atp) (hw : 0 < water) (hd : 0 < adp) (hp : 0 < pi)
    (hn : 0 < hN) (hc : 0 < c₀) :
    Real.log ((atp / c₀) * (water / c₀) / ((adp / c₀) * (pi / c₀) * (hN / c₀))) =
      Real.log atp + Real.log water - Real.log adp - Real.log pi - Real.log hN +
        Real.log c₀ := by
  rw [Real.log_div (by positivity) (by positivity), Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity), Real.log_mul (by positivity) (by positivity),
    Real.log_div ht.ne' hc.ne', Real.log_div hw.ne' hc.ne', Real.log_div hd.ne' hc.ne',
    Real.log_div hp.ne' hc.ne', Real.log_div hn.ne' hc.ne']
  ring

/-- Setting water activity to one leaves two copies of log c₀. This is the
implicit-water expression even when the reference concentration changes. -/
theorem log_implicit_quotient {atp adp pi hN c₀ : ℝ}
    (ht : 0 < atp) (hd : 0 < adp) (hp : 0 < pi) (hn : 0 < hN) (hc : 0 < c₀) :
    Real.log ((atp / c₀) / ((adp / c₀) * (pi / c₀) * (hN / c₀))) =
      Real.log atp - Real.log adp - Real.log pi - Real.log hN + 2 * Real.log c₀ := by
  have unit := log_reaction_quotient ht hc hd hp hn hc
  rw [div_self hc.ne', mul_one] at unit
  rw [unit]
  ring

/-- Same proton reference on both sides. Free [H⁺]_P / [H⁺]_N sets ΔpH. -/
theorem drive_from_free_protons {hN hP c₀ : ℝ} (hn : 0 < hN) (hp : 0 < hP)
    (hc : 0 < c₀) (μ β V : ℝ) :
    drive (μ + Real.log (hN / c₀)) (μ + Real.log (hP / c₀)) (β * V) =
      Real.log (hP / hN) - β * V := by
  rw [drive, Real.log_div hn.ne' hc.ne', Real.log_div hp.ne' hc.ne',
    Real.log_div hp.ne' hn.ne']
  ring

theorem stall_voltage_iff {h a β : ℝ} (hh : 0 < h) (ha : 0 < a) (hb : 0 < β)
    (m : ℕ) (logK unitCost ΔpH V : ℝ) :
    atpRate a m logK (a * unitCost - h * (Real.log 10 * ΔpH - β * V)) = 0 ↔
      V = (Real.log 10 * ΔpH - a * unitCost / h) / β := by
  rw [active_stall hh ha, eq_div_iff hb.ne', mul_comm V, eq_sub_iff_add_eq,
    sub_eq_iff_eq_add, add_comm, eq_comm]

theorem stall_delta_pH_iff {h a : ℝ} (hh : 0 < h) (ha : 0 < a)
    (m : ℕ) (logK unitCost ΔpH β V : ℝ) :
    atpRate a m logK (a * unitCost - h * (Real.log 10 * ΔpH - β * V)) = 0 ↔
      ΔpH = (a * unitCost / h + β * V) / Real.log 10 := by
  rw [active_stall hh ha, eq_div_iff (Real.log_pos (by norm_num : (1 : ℝ) < 10)).ne',
    mul_comm ΔpH, sub_eq_iff_eq_add]

/-- At a stall with implicit water, an explicit cycle with the same other
potentials stalls exactly when the additional dimensionless water term vanishes.
The two kinetic prefactors and affinity shares can differ. -/
theorem same_stall_iff_water_zero {h a k₁ unitCost pmf : ℝ} {m₁ : ℕ} (ha : 0 < a)
    (zero : atpRate a m₁ k₁ (a * unitCost - h * pmf) = 0) (m₂ : ℕ) (k₂ water : ℝ) :
    atpRate a m₂ k₂ (a * (unitCost + water) - h * pmf) = 0 ↔ water = 0 := by
  rw [stall_iff ha, sub_eq_zero] at zero
  rw [stall_iff ha, sub_eq_zero, mul_add, zero, add_eq_left, mul_eq_zero, or_iff_right ha.ne']

end CellsProofs.Chemistry.ATPSynthase

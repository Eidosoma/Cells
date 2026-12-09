import CellsProofs.Chemistry.MitochondrialStall

/-! # Nonpumping NADH oxidation and quinol-dependent oxygen reduction (FR-82)

Each potential includes its standard value and log free activity in a common
frame. Voltage is F(V_N−V_P)/(RT). Positive extent oxidizes the reductant.
The two laws use one and four affinity shares respectively.
-/

namespace CellsProofs.Chemistry.RespiratoryQuinone

open CellsProofs.Transport
open CellsProofs.Chemistry.MitochondrialStall (weight flux_eq_fractional)
noncomputable section

/-- For NDH-2 the second substrate fraction is used once. The oxidase squares
the reduced quinone fraction. At positive concentrations either prefactor lies in (0,1]. -/
theorem saturation_bounds {a k b c : ℝ} (ha : 0 < a) (hk : 0 < k) (hb : 0 < b) (hc : 0 < c)
    (power : ℕ) : 0 < a / (a + k) * (b / (b + c)) ^ power ∧
      a / (a + k) * (b / (b + c)) ^ power ≤ 1 := by
  have h₁ := div_pos ha (add_pos ha hk)
  have h₂ := div_pos hb (add_pos hb hc)
  have ha' : a / (a + k) ≤ 1 := (div_le_one (add_pos ha hk)).mpr (by linarith)
  have hb' : b / (b + c) ≤ 1 := (div_le_one (add_pos hb hc)).mpr (by linarith)
  exact ⟨mul_pos h₁ (pow_pos h₂ power), mul_le_one₀ ha' (pow_nonneg h₂.le _) (pow_le_one₀ h₂.le hb')⟩

/-- NADH and one scalar proton are consumed on N. All five rows are on N. -/
def ndhEnergy (nadh q nad qh₂ hN ψ : ℝ) : ℝ := nad + qh₂ - nadh - q - hN - 0 * ψ

theorem ndh_charge_per_turn : (-1 : ℝ) * (-2) + (-1) * 0 + 1 * (-1) + 1 * 0 - 1 = 0 := by
  norm_num

theorem ndh_voltage_independent (logK nadh q nad qh₂ hN ψ₁ ψ₂ : ℝ) :
    ATPCycle.flux true logK (ndhEnergy nadh q nad qh₂ hN ψ₁) =
    ATPCycle.flux true logK (ndhEnergy nadh q nad qh₂ hN ψ₂) := by simp [ndhEnergy]

theorem ndh_stall (logK nadh q nad qh₂ hN ψ : ℝ) :
    ATPCycle.flux true logK (ndhEnergy nadh q nad qh₂ hN ψ) = 0 ↔
      nad + qh₂ = nadh + q + hN := by
  rw [ATPCycle.stall_iff, ndhEnergy]
  constructor <;> intro h <;> linarith

theorem ndh_direction (logK nadh q nad qh₂ hN ψ : ℝ) :
    (0 < ATPCycle.flux true logK (ndhEnergy nadh q nad qh₂ hN ψ) ↔ nad + qh₂ < nadh + q + hN) ∧
    (ATPCycle.flux true logK (ndhEnergy nadh q nad qh₂ hN ψ) < 0 ↔ nadh + q + hN < nad + qh₂) := by
  rw [ATPCycle.forward_iff, ATPCycle.reverse_iff, ndhEnergy]
  constructor <;> constructor <;> intro h <;> linarith

/-- Admitted proton counts per molecule of oxygen are the integers from 0 to 12. -/
abbrev Count := Fin 13

def oxidaseEnergy (h : Count) (q qh₂ oxygen hN hP ψ : ℝ) : ℝ :=
  2 * (q - qh₂) - oxygen + (h.val : ℝ) * (hP - hN - ψ)

def oxidaseRate (logK x : ℝ) : ℝ := ATPCycle.flux true (logK - Real.log (weight 4 x)) x

theorem oxidase_rate_four (logK x : ℝ) :
    oxidaseRate logK x = Real.exp logK * (1 - Real.exp (x / 4)) :=
  flux_eq_fractional (by decide : 0 < 4) logK x

theorem oxidase_direction (logK x : ℝ) :
    (0 < oxidaseRate logK x ↔ x < 0) ∧ (oxidaseRate logK x < 0 ↔ 0 < x) ∧
      (oxidaseRate logK x = 0 ↔ x = 0) :=
  ⟨ATPCycle.forward_iff _ _, ATPCycle.reverse_iff _ _, ATPCycle.stall_iff _ _⟩

theorem oxidase_neutral (logK q qh₂ oxygen hN hP ψ : ℝ) :
    oxidaseRate logK (oxidaseEnergy 0 q qh₂ oxygen hN hP ψ) =
      oxidaseRate logK (2 * (q - qh₂) - oxygen) := by simp [oxidaseEnergy]

theorem oxidase_stall (h : Count) (hh : h.val ≠ 0) (logK q qh₂ oxygen hN hP ψ : ℝ) :
    oxidaseRate logK (oxidaseEnergy h q qh₂ oxygen hN hP ψ) = 0 ↔
      ψ = hP - hN + (2 * (q - qh₂) - oxygen) / (h.val : ℝ) := by
  have hn : (h.val : ℝ) ≠ 0 := by exact_mod_cast hh
  rw [(oxidase_direction ..).2.2, oxidaseEnergy, ← sub_eq_iff_eq_add', eq_div_iff hn]
  constructor <;> intro h <;> linarith only [h]

/-- Multiplying oxygen activity by a positive factor changes the oxygen
potential by log f. The two saturation prefactors may differ. -/
theorem oxygen_stall_shift (h : Count) (hh : h.val ≠ 0) (k₁ k₂ q qh₂ μ₀ hN hP ψ₁ ψ₂ : ℝ)
    {o f : ℝ} (ho : 0 < o) (hf : 0 < f)
    (h₁ : oxidaseRate k₁ (oxidaseEnergy h q qh₂ (μ₀ + Real.log o) hN hP ψ₁) = 0)
    (h₂ : oxidaseRate k₂ (oxidaseEnergy h q qh₂ (μ₀ + Real.log (f * o)) hN hP ψ₂) = 0) :
    ψ₂ - ψ₁ = -Real.log f / (h.val : ℝ) := by
  rw [(oxidase_stall h hh ..).mp h₁, (oxidase_stall h hh ..).mp h₂, Real.log_mul hf.ne' ho.ne']
  ring

/-- One oxygen turnover carries four electrons and writes h outward proton equivalents. -/
theorem protons_per_electron (h : Count) {j : ℝ} (hj : j ≠ 0) :
    ((h.val : ℝ) * j) / (4 * j) = (h.val : ℝ) / 4 := by
  field_simp
  ring

theorem one_way_ratio (logForward x : ℝ) :
    Real.exp logForward / Real.exp (logForward + x) = Real.exp (-x) := by
  rw [← Real.exp_sub]
  congr 1
  ring

theorem ndh_heat_nonneg (logK nadh q nad qh₂ hN ψ : ℝ) {rt : ℝ} (hrt : 0 ≤ rt) :
    let x := ndhEnergy nadh q nad qh₂ hN ψ
    0 ≤ -(rt / 1000) * ATPCycle.flux true logK x * x := ATPCycle.heat_nonneg true _ _ hrt

theorem oxidase_heat_nonneg (logK x : ℝ) {rt : ℝ} (hrt : 0 ≤ rt) :
    0 ≤ -(rt / 1000) * oxidaseRate logK x * x := ATPCycle.heat_nonneg true _ _ hrt

end
end CellsProofs.Chemistry.RespiratoryQuinone

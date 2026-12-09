import CellsProofs.Chemistry.MitochondrialStall

/-! # ATP synthase at arbitrary proton and ATP counts

The nucleotide side is N. Per forward extent, h protons cross P to N, a ATP
are made, and a scalar protons are consumed at N. The multi-ATP law explicitly
credits a neutral water at P per ATP. The one-ATP law uses its implicit-water
standard potential. All chemical potentials and the voltage F(V_N−V_P)/(RT)
are dimensionless. Positive driving force favors synthesis.
-/

namespace CellsProofs.Chemistry.ATPSynthase

open CellsProofs.Transport
open MitochondrialStall (weight)

noncomputable section

/-- Sum of six stoichiometric rows and electrical work for one forward extent. -/
def affinity (h a adp pi atp water hN hP ψ : ℝ) : ℝ :=
  (-a) * adp + (-a) * pi + a * atp + (h - a) * hN - h * hP + a * water + h * ψ

def cost (adp pi atp water hN : ℝ) : ℝ := atp + water - adp - pi - hN

def drive (hN hP ψ : ℝ) : ℝ := hP - hN - ψ

/-- ATP flux equals the number synthesized per extent times the net extent rate.
The log prefactor may depend on the state. Its exponential is positive. -/
def atpRate (a : ℝ) (m : ℕ) (logK x : ℝ) : ℝ :=
  a * ATPCycle.flux true (logK - Real.log (weight m x)) x

theorem charge_on_each_side (h a : ℝ) :
    (-3) * (-a) + (-2) * (-a) + (-4) * a + (h - a) = h ∧
    -h + 0 * a = -h := by constructor <;> ring

theorem affinity_eq (h a adp pi atp water hN hP ψ : ℝ) :
    affinity h a adp pi atp water hN hP ψ = a * cost adp pi atp water hN -
      h * drive hN hP ψ := by unfold affinity cost drive; ring

/-- With one ATP and a unit water activity in a matched standard frame, the explicit
rows reduce to the one-ATP law's implicit-water energy. -/
theorem one_atp_energy (h adp pi atp hN hP ψ : ℝ) :
    affinity h 1 adp pi atp 0 hN hP ψ =
      atp - adp - pi + (h - 1) * hN - h * hP + h * ψ := by unfold affinity; ring

theorem rate_eq_fractional (a : ℝ) {m : ℕ} (hm : 0 < m) (logK x : ℝ) :
    atpRate a m logK x = a * (Real.exp logK * (1 - Real.exp (x / m))) := by
  rw [atpRate, MitochondrialStall.flux_eq_fractional hm]

theorem one_atp_rate (logK x : ℝ) : atpRate 1 1 logK x = ATPCycle.flux true logK x := by
  simp [atpRate, weight]

theorem stall_iff {a : ℝ} (ha : 0 < a) (m : ℕ) (logK x : ℝ) :
    atpRate a m logK x = 0 ↔ x = 0 := by
  rw [atpRate, mul_eq_zero, or_iff_right ha.ne', ATPCycle.stall_iff]

theorem active_stall {h a : ℝ} (hh : 0 < h) (ha : 0 < a) (m : ℕ)
    (logK unitCost pmf : ℝ) :
    atpRate a m logK (a * unitCost - h * pmf) = 0 ↔ pmf = (a * unitCost) / h := by
  rw [stall_iff ha, sub_eq_zero, eq_div_iff hh.ne', mul_comm pmf, eq_comm]

theorem synthesis_iff {h a : ℝ} (hh : 0 < h) (ha : 0 < a) (m : ℕ)
    (logK unitCost pmf : ℝ) :
    0 < atpRate a m logK (a * unitCost - h * pmf) ↔ (a * unitCost) / h < pmf := by
  rw [atpRate, mul_pos_iff_of_pos_left ha, ATPCycle.forward_iff, sub_neg,
    div_lt_iff₀ hh, mul_comm pmf]

theorem hydrolysis_iff {h a : ℝ} (hh : 0 < h) (ha : 0 < a) (m : ℕ)
    (logK unitCost pmf : ℝ) :
    atpRate a m logK (a * unitCost - h * pmf) < 0 ↔ pmf < (a * unitCost) / h := by
  simp [atpRate, mul_neg_iff, ha, not_lt_of_ge ha.le, ATPCycle.reverse_iff, sub_pos,
    lt_div_iff₀ hh, mul_comm pmf]

/-- Two positive-state clamps may have different prefactors and affinity shares. The
required change in driving force depends only on the change in chemical cost per ATP. -/
theorem stall_shift {h a : ℝ} (hh : 0 < h) (ha : 0 < a) (m₁ m₂ : ℕ)
    (k₁ k₂ c₁ c₂ p₁ p₂ : ℝ)
    (zero₁ : atpRate a m₁ k₁ (a * c₁ - h * p₁) = 0)
    (zero₂ : atpRate a m₂ k₂ (a * c₂ - h * p₂) = 0) :
    p₂ - p₁ = (a / h) * (c₂ - c₁) := by
  rw [(active_stall hh ha ..).mp zero₁, (active_stall hh ha ..).mp zero₂]
  ring

theorem cost_shift (adp pi atp water hN dADP dPi dATP dWater dHN : ℝ) :
    cost (adp + dADP) (pi + dPi) (atp + dATP) (water + dWater) (hN + dHN) -
      cost adp pi atp water hN = dATP - dADP - dPi + dWater - dHN := by unfold cost; ring

/-- Changes of a positive activity ratio enter logarithmically at a fixed standard state. -/
theorem log_load_ratio {q₁ q₂ : ℝ} (h₁ : 0 < q₁) (h₂ : 0 < q₂) :
    Real.log q₂ - Real.log q₁ = Real.log (q₂ / q₁) := (Real.log_div h₂.ne' h₁.ne').symm

end
end CellsProofs.Chemistry.ATPSynthase

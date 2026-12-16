import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Amounts and volumes in two samples, or along a differentiable trajectory.
These readout identities do not prescribe how a biological source or sink responds to swelling. -/

namespace CellsProofs.Chemistry.TurnoverVolume

/-- Concentration relative to a control is the retained amount fraction
divided by the relative water volume. The conversion factors cancel. -/
theorem relative_concentration (n₀ n₁ v₀ v₁ : ℝ) :
    (n₁ / v₁) / (n₀ / v₀) = (n₁ / n₀) / (v₁ / v₀) :=
  div_div_div_comm _ _ _ _

/-- When water and solute are both lost, the concentration falls exactly
when the retained solute fraction is smaller than the water fraction. -/
theorem falls_iff {n₀ v₀ v₁ : ℝ} (hn : 0 < n₀) (h₀ : 0 < v₀) (h₁ : 0 < v₁)
    (n₁ : ℝ) : n₁ / v₁ < n₀ / v₀ ↔ n₁ / n₀ < v₁ / v₀ := by
  rw [div_lt_div_iff₀ h₁ h₀, div_lt_div_iff₀ hn h₀, mul_comm n₀ v₁]

/-- Losing solute while gaining water forces a fall even if neither
starting pool was published. -/
theorem loss_with_water_gain {n₀ n₁ v₀ v₁ : ℝ} (hn : 0 < n₀)
    (h₀ : 0 < v₀) (loss : n₁ < n₀) (gain : v₀ < v₁) : n₁ / v₁ < n₀ / v₀ :=
  (falls_iff hn h₀ (h₀.trans gain) n₁).2
    (lt_trans ((div_lt_one hn).2 loss) ((one_lt_div h₀).2 gain))

/-- For two isosmotic endpoints at the same positive bath concentration,
the total osmole change determines the water change without an initial volume.
This uses all osmotically active particles, not just the tracked solute. -/
theorem isosmotic_change {bath n₀ n₁ v₀ v₁ : ℝ}
    (hb : 0 < bath) (h₀ : 0 < v₀) (h₁ : 0 < v₁)
    (before : n₀ / v₀ = bath) (after : n₁ / v₁ = bath) :
    v₁ - v₀ = (n₁ - n₀) / bath := by
  rw [(div_eq_iff h₀.ne').mp before, (div_eq_iff h₁.ne').mp after,
      ← mul_sub, mul_div_cancel_left₀ _ hb.ne']

/-- Concentration change separates into a net amount change and dilution of the initial pool. -/
theorem endpoint_change (n₀ n₁ : ℝ) {v₀ v₁ : ℝ} (h₀ : 0 < v₀) (h₁ : 0 < v₁) :
    n₁ / v₁ - n₀ / v₀ = (n₁ - n₀) / v₁ - (n₀ / v₀) * ((v₁ - v₀) / v₁) := by
  field_simp [h₀.ne', h₁.ne']
  ring

/-- Gross production and loss enter the concentration slope only through their difference. -/
theorem concentration_rate {amount volume : ℝ → ℝ} {t made lost waterRate : ℝ}
    (hn : HasDerivAt amount (made - lost) t) (hv : HasDerivAt volume waterRate t)
    (pos : 0 < volume t) :
    HasDerivAt (fun s => amount s / volume s)
      ((made - lost) / volume t - (amount t / volume t) * (waterRate / volume t)) t := by
  convert hn.div hv pos.ne' using 1
  field_simp [pos.ne']
  ring

end CellsProofs.Chemistry.TurnoverVolume

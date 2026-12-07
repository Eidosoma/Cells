import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # One ligand binding to one site at equilibrium

Bobbin et al., doi:10.1039/D3DD00077J, derive the Langmuir fraction from equal
association and dissociation rates. This Lean 4 proof uses free ligand in mM
and the dissociation constant of the one-step case of `cells.binding.rapid_binding@1`.
Upstream theorem: `langmuir_single_site_kinetic_derivation`, ATOMS Lab,
`LeanChemicalTheories` revision 00841fedb86c0af282f515eda7e83a525a42e048.
-/

namespace CellsProofs.Chemistry.SingleSite

/-- Fraction of sites occupied at free ligand concentration `c` and dissociation constant `kd`. -/
noncomputable def occupancy (c kd : ℝ) : ℝ := c / (kd + c)

theorem occupancy_from_rates {c free bound onRate offRate : ℝ}
    (hc : 0 ≤ c) (hsites : 0 < free + bound) (hon : 0 < onRate) (hoff : 0 < offRate)
    (balance : onRate * c * free = offRate * bound) :
    bound / (free + bound) = occupancy c (offRate / onRate) := by
  apply (div_eq_div_iff hsites.ne' (add_pos_of_pos_of_nonneg (div_pos hoff hon) hc).ne').2
  field_simp [hon.ne']
  nlinarith only [balance]

/-- The two forms have log weights zero and log(c) − log(kd) in the mM frame. -/
theorem occupancy_from_log_weights {c kd : ℝ} (hc : 0 < c) (hk : 0 < kd) :
    let weight := Real.exp (Real.log c - Real.log kd)
    weight / (1 + weight) = occupancy c kd := by
  dsimp only
  rw [Real.exp_sub, Real.exp_log hc, Real.exp_log hk]
  apply (div_eq_div_iff (by positivity : 0 < 1 + c / kd).ne' (add_pos hk hc).ne').2
  field_simp

/-- A binding site loses its ligand by dissociation or internalisation. At
steady occupancy the import through a patch equals its saturable rate times
patch area. Binding and internalisation multipliers refer to the same epoch. -/
theorem steady_site_uptake {c free bound mb mi kon koff kint area : ℝ}
    (hc : 0 ≤ c) (hs : 0 < free + bound) (hmb : 0 < mb) (hon : 0 < kon)
    (hloss : 0 < mb * koff + mi * kint) (ha : 0 < area)
    (balance : (mb * kon) * c * free = (mb * koff + mi * kint) * bound) :
    area * (mi * kint * (free + bound) / area) *
      occupancy c ((mb * koff + mi * kint) / (mb * kon)) = mi * kint * bound := by
  rw [← occupancy_from_rates hc hs (mul_pos hmb hon) hloss balance]
  field_simp [ha.ne', hs.ne']
  ring

/-- Away from stationarity the fine-minus-reduced uptake equals the signed
binding imbalance times minus the internalisation rate divided by the local
relaxation rate. All three rates here already include their epoch multipliers. -/
theorem uptake_departure {c assoc loss : ℝ} (hc : 0 ≤ c) (ha : 0 < assoc)
    (hl : 0 < loss) (capacity bound internal : ℝ) :
    internal * bound - internal * capacity * occupancy c (loss / assoc) =
      -internal * (assoc * c * (capacity - bound) - loss * bound) / (assoc * c + loss) := by
  have hd : 0 < assoc * c + loss := add_pos_of_nonneg_of_pos (mul_nonneg ha.le hc) hl
  have hkm : 0 < loss / assoc + c := add_pos_of_pos_of_nonneg (div_pos hl ha) hc
  have occ : occupancy c (loss / assoc) = assoc * c / (assoc * c + loss) := by
    unfold occupancy
    apply (div_eq_div_iff hkm.ne' hd.ne').2
    field_simp [ha.ne']
    ring
  rw [occ]
  field_simp [hd.ne']
  ring

end CellsProofs.Chemistry.SingleSite

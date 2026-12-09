import CellsProofs.Chemistry.RespiratoryQuinone

/-! # PEP-dependent sugar group translocation

One positive extent imports an uncharged sugar from P, consumes PEP on N and
produces a sugar phosphate and pyruvate on N. Activities are dimensionless
relative to a common standard concentration. Voltage is F(V_N−V_P)/(RT).
-/

namespace CellsProofs.Chemistry.SugarPhosphotransfer

open CellsProofs.Transport
noncomputable section

/-- Signed material rates in the order Sugar(P), PEP(N), SugarP(N), pyruvate(N). -/
def rows (j : ℝ) : Fin 4 → ℝ := ![-j, -j, j, j]

theorem material_balance (j : ℝ) :
    rows j 0 + rows j 2 = 0 ∧ rows j 1 + rows j 2 = 0 ∧ rows j 1 + rows j 3 = 0 := by
  simp [rows]

theorem side_charges (j : ℝ) :
    0 * rows j 0 = 0 ∧ (-3) * rows j 1 + (-2) * rows j 2 + (-1) * rows j 3 = 0 := by
  simp [rows]
  ring

theorem sugar_per_pep {j : ℝ} (hj : j ≠ 0) :
    rows j 2 / (-rows j 1) = 1 ∧ rows j 3 / (-rows j 0) = 1 := by simp [rows, hj]

/-- The electrical term vanishes since the crossing species is neutral. -/
def energy (g₀ sugar pep sugarP pyr ψ : ℝ) : ℝ :=
  g₀ + Real.log sugarP + Real.log pyr - Real.log sugar - Real.log pep - 0 * ψ

def stallSugar (g₀ pep sugarP pyr : ℝ) : ℝ := Real.exp g₀ * sugarP * pyr / pep

theorem energy_at_load (g₀ ψ : ℝ) {s e p y : ℝ}
    (hs : 0 < s) (he : 0 < e) (hp : 0 < p) (hy : 0 < y) :
    energy g₀ s e p y ψ = Real.log (stallSugar g₀ e p y / s) := by
  have hnum := mul_pos (mul_pos (Real.exp_pos g₀) hp) hy
  rw [energy, stallSugar, Real.log_div (div_pos hnum he).ne' hs.ne', Real.log_div hnum.ne' he.ne',
    Real.log_mul (mul_pos (Real.exp_pos g₀) hp).ne' hy.ne', Real.log_mul (Real.exp_ne_zero _) hp.ne',
    Real.log_exp]
  ring

theorem voltage_independent (k g₀ s e p y ψ₁ ψ₂ : ℝ) :
    ATPCycle.flux true k (energy g₀ s e p y ψ₁) =
      ATPCycle.flux true k (energy g₀ s e p y ψ₂) := by simp [energy]

theorem detailed_balance (k g₀ ψ : ℝ) {s e p y : ℝ}
    (hs : 0 < s) (he : 0 < e) (hp : 0 < p) (hy : 0 < y) :
    Real.exp k / Real.exp (k + energy g₀ s e p y ψ) = s / stallSugar g₀ e p y := by
  have hr : 0 < stallSugar g₀ e p y := div_pos (mul_pos (mul_pos (Real.exp_pos _) hp) hy) he
  rw [RespiratoryQuinone.one_way_ratio, energy_at_load _ _ hs he hp hy, Real.exp_neg,
    Real.exp_log (div_pos hr hs), inv_div]

/-- With products and standards fixed, an external sugar above the chemical root
drives uptake. A positive prefactor can change independently between clamps. -/
theorem load_direction (k g₀ ψ : ℝ) {s e p y : ℝ}
    (hs : 0 < s) (he : 0 < e) (hp : 0 < p) (hy : 0 < y) :
    let j := ATPCycle.flux true k (energy g₀ s e p y ψ)
    (0 < j ↔ stallSugar g₀ e p y < s) ∧ (j < 0 ↔ s < stallSugar g₀ e p y) ∧
      (j = 0 ↔ stallSugar g₀ e p y = s) := by
  have hr : 0 < stallSugar g₀ e p y := div_pos (mul_pos (mul_pos (Real.exp_pos _) hp) hy) he
  have hq := div_pos hr hs
  dsimp only
  rw [ATPCycle.forward_iff, ATPCycle.reverse_iff, ATPCycle.stall_iff,
    energy_at_load _ _ hs he hp hy, Real.log_neg_iff hq, Real.log_pos_iff hq.le,
    div_lt_one hs, one_lt_div hs]
  refine ⟨Iff.rfl, Iff.rfl, ?_⟩
  constructor
  · intro h
    exact (div_eq_one_iff_eq hs.ne').mp (Real.eq_one_of_pos_of_log_eq_zero hq h)
  · intro h
    rw [h, div_self hs.ne', Real.log_one]

theorem load_shift (g₀ pep factor pyr sugarP : ℝ) :
    stallSugar g₀ (factor * pep) sugarP pyr = stallSugar g₀ pep sugarP pyr / factor ∧
    stallSugar g₀ pep sugarP (factor * pyr) = factor * stallSugar g₀ pep sugarP pyr := by
  simp [stallSugar, div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc]

theorem bounded_saturation {s k e l : ℝ} (hs : 0 < s) (hk : 0 < k) (he : 0 < e) (hl : 0 < l) :
    0 < s / (s + k) * (e / (e + l)) ∧ s / (s + k) * (e / (e + l)) ≤ 1 := by
  simpa using RespiratoryQuinone.saturation_bounds hs hk he hl 1

theorem heat_nonneg (k g₀ s e p y ψ : ℝ) {rt : ℝ} (hrt : 0 ≤ rt) :
    let x := energy g₀ s e p y ψ
    0 ≤ -(rt / 1000) * ATPCycle.flux true k x * x := ATPCycle.heat_nonneg true _ _ hrt

end
end CellsProofs.Chemistry.SugarPhosphotransfer

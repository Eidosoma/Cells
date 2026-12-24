import CellsProofs.Chemistry.SaturableReaction

/-! # Symmetric constitutive modifiers of a reversible reaction (D550)

Evaluate all factors at the same state. They need not be constant or independent.
A closed gate can stop both directions even with a nonzero driving force. -/

namespace CellsProofs.Chemistry.ReactionModifiers
noncomputable section
open SaturableReaction

variable {I : Type*} [Fintype I] {f : I → ℝ}

/-- For positive factors the kernel adds their logs to one shared prefactor. -/
theorem log_scale (hf : ∀ i, 0 < f i) (k x : ℝ) (m : ℕ) :
    net (k + ∑ i, Real.log (f i)) x m = (∏ i, f i) * net k x m := by
  have hp : 0 < ∏ i, f i := Finset.prod_pos fun i _ => hf i
  rw [← Real.log_prod _ _ (fun i _ => (hf i).ne')]
  unfold net
  rw [Real.exp_add, Real.exp_log hp]
  ring

/-- A positive common scale cancels from the complete turnover ratio. -/
theorem gross_ratio (hf : ∀ i, 0 < f i) {m : ℕ} (hm : 0 < m) (k x : ℝ) :
    let forward := Real.exp k / CellsProofs.Chemistry.MitochondrialStall.weight m x
    let reverse := forward * Real.exp x
    ((∏ i, f i) * forward) / ((∏ i, f i) * reverse) = Real.exp (-x) := by
  dsimp only
  rw [mul_div_mul_left _ _ (Finset.prod_pos (fun i _ => hf i)).ne']
  exact (gross_fluxes hm k x).1

theorem gated_zero (k x : ℝ) {m : ℕ} (hm : 0 < m) :
    (∏ i, f i) * net k x m = 0 ↔ (∃ i, f i = 0) ∨ x = 0 := by
  rw [mul_eq_zero, Finset.prod_eq_zero_iff, (direction hm k x).2.1]
  simp

theorem gated_heat (hf : ∀ i, 0 ≤ f i) (k x : ℝ) {m : ℕ} (hm : 0 < m)
    {rt : ℝ} (ht : 0 ≤ rt) :
    0 ≤ -(rt / 1000) * ((∏ i, f i) * net k x m) * x := by
  rw [show -(rt / 1000) * ((∏ i, f i) * net k x m) * x =
    (∏ i, f i) * (-(rt / 1000) * net k x m * x) by ring]
  exact mul_nonneg (Finset.prod_nonneg fun i _ => hf i) (dissipation hm k x ht)

end
end CellsProofs.Chemistry.ReactionModifiers

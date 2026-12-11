import CellsProofs.Chemistry.MitochondrialStall
import CellsProofs.Chemistry.ReactionCycles
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! # Local detailed balance of a saturable passive reaction (FR-89)
All activities and kinetic constants are in one concentration frame. X is
forward free energy divided by RT. Rates below are for an enabled route.
-/

namespace CellsProofs.Chemistry.SaturableReaction

open CellsProofs.Transport
open CellsProofs.Chemistry.MitochondrialStall (weight weight_pos flux_eq_fractional)
open scoped BigOperators

noncomputable section

def denominator (independent : Bool) (reactants products : ℝ) : ℝ :=
  if independent then reactants * products else reactants + products - 1

theorem denominator_pos (independent : Bool) {a b : ℝ} (ha : 1 ≤ a) (hb : 1 ≤ b) :
    0 < denominator independent a b := by
  cases independent <;> simp only [denominator, Bool.false_eq_true, if_false, if_true]
  · linarith
  · exact mul_pos (by linarith) (by linarith)

theorem saturation_product {S : Type*} [Fintype S] (z : S → ℝ) (hz : ∀ s, 0 ≤ z s) :
    1 ≤ ∏ s, Real.exp (z s) := by
  rw [← Real.exp_sum]
  exact Real.one_le_exp (Finset.sum_nonneg fun s _ => hz s)

theorem basal_pos {basal hill : ℝ} (hl : 0 ≤ basal) (hu : basal < 1) (hh : 0 < hill) :
    0 < basal + (1 - basal) * hill := add_pos_of_nonneg_of_pos hl (mul_pos (by linarith) hh)

/-- The K terms used in the reverse log numerator cancel the bind-time Haldane correction. -/
theorem haldane {S : Type*} [Fintype S] (a b c k : S → ℝ) (c₀ d m : ℝ) :
    (d + ∑ i, (b i - a i) * (k i - c₀)) / m +
      (∑ i, b i * (c i - k i)) / m - (∑ i, a i * (c i - k i)) / m =
      (d + ∑ i, (b i - a i) * (c i - c₀)) / m := by
  rw [← add_div, ← sub_div]
  congr 1
  rw [add_assoc, add_sub_assoc, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring

def net (logScale x : ℝ) (m : ℕ) : ℝ := Real.exp logScale * (1 - Real.exp (x / m))

theorem direction {m : ℕ} (hm : 0 < m) (k x : ℝ) :
    (0 < net k x m ↔ x < 0) ∧ (net k x m = 0 ↔ x = 0) ∧ (net k x m < 0 ↔ 0 < x) := by
  unfold net
  rw [← flux_eq_fractional hm]
  exact ⟨ATPCycle.forward_iff _ _, ATPCycle.stall_iff _ _, ATPCycle.reverse_iff _ _⟩

theorem stall_quotient {m : ℕ} (hm : 0 < m) (k logR logP delta : ℝ) :
    net k (logP + delta - logR) m = 0 ↔ Real.exp logP / Real.exp logR = Real.exp (-delta) := by
  rw [(direction hm ..).2.1, ← ReactionCycles.zero_affinity_iff_quotient]
  constructor <;> intro h <;> linarith

theorem dissipation {m : ℕ} (hm : 0 < m) (k x : ℝ) {rt : ℝ} (ht : 0 ≤ rt) :
    0 ≤ -(rt / 1000) * net k x m * x := by
  unfold net
  rw [← flux_eq_fractional hm]
  exact ATPCycle.heat_nonneg true _ _ ht

/-- The ratio of complete forward and reverse turnovers uses the full X at every share. -/
theorem gross_fluxes {m : ℕ} (hm : 0 < m) (k x : ℝ) :
    let f := Real.exp k / weight m x
    let r := f * Real.exp x
    f / r = Real.exp (-x) ∧ f - r = net k x m := by
  dsimp only
  have h : 0 < Real.exp k / weight m x := div_pos (Real.exp_pos _) (weight_pos hm _)
  constructor
  · rw [← div_div, div_self h.ne', one_div, Real.exp_neg]
  · unfold net
    rw [← flux_eq_fractional hm, ATPCycle.flux_eq_mass_action, Real.exp_sub,
      Real.exp_log (weight_pos hm _)]
    ring

/-- At equilibrium the derivative of the positive, possibly state-dependent prefactor drops out. -/
theorem equilibrium_derivative {q x : ℝ → ℝ} {t q' x' m : ℝ}
    (hq : HasDerivAt q q' t) (hx : HasDerivAt x x' t) (heq : x t = 0) :
    HasDerivAt (fun s => q s * (1 - Real.exp (x s / m))) (-(q t / m) * x') t := by
  have h := hq.mul ((hasDerivAt_const t (1 : ℝ)).sub (hx.div_const m).exp)
  convert h using 1
  simp [heq]
  ring

/-- The SSPRK(3,3) stage contribution is nonnegative at every nonnegative step. -/
theorem stage_heat {h k d₁ d₂ d₃ : ℝ} (hh : 0 ≤ h) (hk : 0 ≤ k)
    (h₁ : 0 ≤ d₁) (h₂ : 0 ≤ d₂) (h₃ : 0 ≤ d₃) :
    0 ≤ h * k * (d₁ + d₂ + 4 * d₃) / 6 := by positivity

def mixedHeat (nonreversing : Bool) (share quad : ℝ) : ℝ :=
  if nonreversing = true ∧ 0 ≤ share then share else quad

theorem mixed_heat_nonneg (nonreversing : Bool) (share : ℝ) {quad : ℝ} (hq : 0 ≤ quad) :
    0 ≤ mixedHeat nonreversing share quad := by
  unfold mixedHeat
  split
  · rename_i h; exact h.2
  · exact hq

theorem negative_share_fallback (nonreversing : Bool) {share : ℝ} (quad : ℝ) (hs : share < 0) :
    mixedHeat nonreversing share quad = quad := by simp [mixedHeat, not_le.mpr hs]

end
end CellsProofs.Chemistry.SaturableReaction

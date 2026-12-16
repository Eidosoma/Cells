import CellsProofs.Chemistry.ReactionSpectralBound
import CellsProofs.Chemistry.SaturableReaction

/-! # Ideal mass action at the rate, step and mixed-node accounting boundaries -/

namespace CellsProofs.Chemistry.IdealReactionLimits

open ReactionSpectralBound SaturableReaction

/-- With strictly positive factors the reverse turnover can be combined
in log space. Neither individual exponential needs to be representable. -/
theorem combined_reverse {k m : ℝ} (hk : 0 < k) (hm : 0 < m) (x : ℝ) :
    k * m * Real.exp x = Real.exp (Real.log k + Real.log m + x) := by
  rw [Real.exp_add, Real.exp_add, Real.exp_log hk, Real.exp_log hm]

/-- A large reverse drive can cancel a small prefactor even when the two
one-way rates are extremely different. Units use a unit reference rate. -/
theorem compensated_reverse {k m : ℝ} (hk : 0 < k) (hm : 0 < m) :
    k * m * Real.exp (-(Real.log k + Real.log m)) = 1 := by
  rw [combined_reverse hk hm, add_neg_cancel, Real.exp_zero]

/-- At unit rate, zero standard bias and fixed product activity, the net
flux increases one-for-one with reactant activity, even at the reversal. -/
theorem unit_flux_slope {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    HasDerivAt (fun x => Real.exp (Real.log x) - Real.exp (Real.log b)) 1 a := by
  apply ((hasDerivAt_id' a).sub_const b).congr_of_eventuallyEq
  filter_upwards [lt_mem_nhds ha] with x hx
  rw [Real.exp_log hx, Real.exp_log hb]

/-- The signed SSPRK(3,3) extent of a symmetric first-order pair, c = h k. -/
noncomputable def extent (b c x : ℝ) : ℝ :=
  let d := c * (x - b)
  let mid := (d + c * ((x - d) - (b + d))) / 4
  c * ((x - b) + ((x - d) - (b + d)) + 4 * ((x - mid) - (b + mid))) / 6

/-- Differentiate with respect to starting A while holding B fixed, including A = B. -/
theorem extent_slope (a b c : ℝ) :
    HasDerivAt (extent b c) (c * (1 - c + 2 * c^2 / 3)) a := by
  have eq : extent b c = fun x => (x - b) * c * (1 - c + 2 * c^2 / 3) :=
    funext fun x => (linear_pair_extent x b c).2
  rw [eq]
  simpa using (((hasDerivAt_id' a).sub_const b).mul_const c).mul_const (1 - c + 2 * c^2 / 3)

/-- Changing the heat and work together leaves the ledger residual unchanged. -/
theorem residual_blind (energy heat work change : ℝ) :
    energy + (heat + change) - (work + change) = energy + heat - work := by ring

/-- For nonnegative quadrature, selecting by sampled signs alone admits
negative heat exactly when those signs agree and the share is negative. -/
theorem sign_only_failure (same : Bool) (share : ℝ) {quad : ℝ} (hq : 0 ≤ quad) :
    (if same then share else quad) < 0 ↔ same = true ∧ share < 0 := by
  cases same <;> simp [not_lt.mpr hq]

/-- Summing the guarded rule over any number of passive routes on one mixed node. -/
theorem mixed_node_heat {R : Type*} [Fintype R] (same : R → Bool)
    (share d₁ d₂ d₃ : R → ℝ) {h rt : ℝ} (hh : 0 ≤ h) (ht : 0 ≤ rt)
    (hd : ∀ i, 0 ≤ d₁ i ∧ 0 ≤ d₂ i ∧ 0 ≤ d₃ i) :
    0 ≤ ∑ i, mixedHeat (same i) (share i) (h * rt * (d₁ i + d₂ i + 4 * d₃ i) / 6) :=
  Finset.sum_nonneg fun i _ => mixed_heat_nonneg _ _
    (stage_heat hh ht (hd i).1 (hd i).2.1 (hd i).2.2)

end CellsProofs.Chemistry.IdealReactionLimits

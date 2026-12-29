import CellsProofs.Chemistry.BindingDemand

/-! # Response and descent at a binding trial

The residual is the signed inventory at the proposed free concentrations
minus the requested total. It need not vanish. Control the retained columns
by one-sided residual bounds and the common column by a single projection.
All concentrations use mM. The change of log coordinates is exact.
Storage of the response and the linear solve have separate error bounds. -/

namespace CellsProofs.Chemistry.BindingTrial

open BindingEnsemble BindingScale BindingDemand BindingMultiplicity
open scoped Matrix

noncomputable section

variable {I : Type*} [Fintype I] {x t e b w : I → ℝ} {k : I → ℕ}
  {T M K q ρ ε r : ℝ} {a : Option I → ℝ} {j : I}

/-- Use the sign of the held-ligand residual. -/
def trial (k : I → ℕ) (x t e : I → ℝ) (T : ℝ) (a : Option I → ℝ) : Prop :=
  ∀ i, x i - T * fraction a (some i) * (k i : ℝ) - t i = e i

theorem recenter (h : trial k x t e T a) : balance k x (t + e) T a := by
  intro i
  rw [Pi.add_apply]
  linarith only [h i]

/-- One projected residual suffices. The right side is a sum of
nonnegative terms at every physical trial, even near exhaustion. -/
theorem projected (hk : ∀ i, 0 < k i) (h : trial k x t e T a) :
    T + pool k t + pool k e = T * fraction a none + pool k x := by
  rw [← spare hk (recenter h), add_assoc]
  simp only [pool, Pi.add_apply, add_div, Finset.sum_add_distrib]

omit [Fintype I] in
/-- A componentwise upper bound suffices for the pivot demand. -/
theorem demand_le (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (upper : ∀ i, e i ≤ b i) (j : I) :
    demand k (t + b) T j ≤ demand k (t + e) T j :=
  div_le_div_of_nonneg_right (by simp only [Pi.add_apply]; linarith only [upper j])
    (mul_pos hT (Nat.cast_pos.mpr (hk j))).le

variable [DecidableEq I]

/-- Lower bounds for the diagonal budgets. Use r from the whole
projection, independently of the componentwise upper bounds b. -/
def allowance (k : I → ℕ) (t b : I → ℝ) (M K r : ℝ) (j i : I) : ℝ :=
  if i = j then M^2 * r / K else -(t i + b i) * k i

theorem allowance_le (hk : ∀ i, 0 < k i) (h : trial k x t e T a)
    (upper : ∀ i, e i ≤ b i) (room : r ≤ T * fraction a none + pool k x)
    (maxCount : ∀ i, (k i : ℝ) ≤ K) (M : ℝ) (j i : I) :
    allowance k t b M K r j i ≤ budget k (t + e) T M K j i := by
  unfold allowance budget
  split
  · rw [spare hk (recenter h)]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left room (sq_nonneg _))
      ((Nat.cast_nonneg _).trans (maxCount j))
  · exact mul_le_mul_of_nonneg_right (by simp only [Pi.add_apply]; linarith only [upper i])
      (Nat.cast_nonneg _)

/-- The common direction can have an error floor even when separate
intervals for the residual coordinates give no positive lower bound
on spare stock. This estimate does not require convergence. -/
theorem response (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (h : trial k x t e T a) (upper : ∀ i, e i ≤ b i) (ht : ∀ i, t i + b i ≤ 0)
    (room : r ≤ T * fraction a none + pool k x) (maxCount : ∀ i, (k i : ℝ) ≤ K)
    (common : ∀ i, (k i : ℝ) * w i = M) (hw : w j ≠ 0)
    (pos : 0 < q) (req : q ≤ demand k (t + b) T j)
    (hr : 0 ≤ ρ) (floor : ∀ i, ρ ≤ allowance k t b M K r j i)
    (hε : 0 ≤ ε) (A : Matrix I I ℝ) (z : I → ℝ) (hz : z ≠ 0) :
    let R := BindingPivot.inBasis (hessian x T a k) w j
    let Q := dotProduct z (R *ᵥ z)
    (∀ i l, |A i l - R i l| ≤ ε * max ρ |R i l|) →
    0 < Q ∧ |dotProduct z (A *ᵥ z) - Q| ≤ (4 * Fintype.card I * ε / q) * Q := by
  intro R Q err
  have nonpos (i) : (t + e) i ≤ 0 := by
    rw [Pi.add_apply]
    linarith only [upper i, ht i]
  have pivot := req.trans (demand_le (t := t) hT hk upper j)
  have minBudget (i) := (floor i).trans (allowance_le hk h upper room maxCount M j i)
  have eq := recenter h
  refine ⟨?_, with_floor hx hT hk nonpos eq maxCount w M common pos pivot hr minBudget hε A z err⟩
  have low := (from_totals hx hT hk nonpos eq w M common j z).1
  rw [← scale_eq] at low
  have p := mul_pos (pos.trans_le pivot) (scale_pos hx hT.le a k hw M hz)
  exact pos_of_mul_pos_right (p.trans_le low) (by norm_num)

omit [DecidableEq I] in
/-- A signed error bound on the projected linear equation suffices for
descent. The defect uses the exact e, so rounding the right-hand side
must also be accounted for. A can be nonsymmetric. -/
theorem descent {A R B : Matrix I I ℝ} {z : I → ℝ} {θ η : ℝ}
    (pos : 0 < dotProduct z (R *ᵥ z)) (storage : θ < 1) (solver : η < 1)
    (err : |dotProduct z (A *ᵥ z) - dotProduct z (R *ᵥ z)| ≤ θ * dotProduct z (R *ᵥ z))
    (defect : dotProduct z ((A *ᵥ z) + (Bᵀ *ᵥ e)) ≤ η * dotProduct z (A *ᵥ z)) :
    dotProduct e (B *ᵥ z) ≤ -(1 - η) * (1 - θ) * dotProduct z (R *ᵥ z) ∧
    -(1 - η) * (1 - θ) * dotProduct z (R *ᵥ z) < 0 := by
  rw [dotProduct_add, Matrix.dotProduct_mulVec z Bᵀ, Matrix.vecMul_transpose,
    dotProduct_comm (B *ᵥ z)] at defect
  have ls := sub_pos.mpr solver
  have lp := sub_pos.mpr storage
  constructor
  · linarith only [defect, mul_le_mul_of_nonneg_left (abs_le.mp err).1 ls.le]
  · exact mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (neg_neg_of_pos ls) lp) pos

end
end CellsProofs.Chemistry.BindingTrial

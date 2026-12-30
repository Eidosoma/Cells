import CellsProofs.Tissue.TubePressure

/-! # A posteriori rate bounds for the FR-67 pressure solve

Use the pressure error equations on a closed set S of nodes. The
approximation honors every pressure pin. A rigid row has coefficient
zero. The residual, storage rates and their error budgets use pL/s.
No assumption about the numerical linear solver enters the bounds.
-/

namespace CellsProofs.Tissue.TubeCertificate

open TubePressure
open ReservoirFaceBalance (face_power)
noncomputable section

variable {N E : Type*} [DecidableEq N] [Fintype E] [Fintype N]
variable (G : Network N E) {S free : Finset N} {k p a : N → ℝ}

/-- Edges carrying positive pressure error out of its positive set
cannot contribute a net inward flow. At a fixed pin the pressure error is zero. -/
theorem cut {d : N → ℝ} (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S) :
    0 ≤ ∑ i ∈ S, (if 0 < d i then (1:ℝ) else 0) * outflow G d i := by
  let w (i : N) : ℝ := if i ∈ S then (if 0 < d i then 1 else 0) else 0
  have eqn := face_power w (outflow G d) G.tail G.head (discharge G d) (fun _ => rfl)
  dsimp [w] at eqn
  simp only [ite_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter] at eqn ⊢
  rw [eqn]
  refine Finset.sum_nonneg fun e _ => ?_
  simp only [closed e]
  have g := G.positive e
  by_cases ht : 0 < d (G.tail e) <;> by_cases hh : 0 < d (G.head e) <;>
    by_cases hs : G.head e ∈ S <;> simp [ht, hh, hs, discharge] <;>
    nlinarith

/-- Even the sum of all positive rate errors is bounded by the sum
of positive residuals. Set d to the negative error for the other side. -/
theorem positive {d r : N → ℝ} (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    (hk : ∀ i, 0 ≤ k i) (pins : ∀ i ∉ free, d i = 0)
    (row : ∀ i ∈ free, outflow G d i + k i*d i = r i) :
    ∑ i ∈ S, max (k i*d i) 0 ≤ ∑ i ∈ S, max (r i) 0 := by
  have h := cut G (d := d) closed
  apply le_trans (le_add_of_nonneg_left h)
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases hd : 0 < d i
  · have hi : i ∈ free := by
      by_contra no
      exact hd.ne' (pins i no)
    rw [if_pos hd, one_mul, max_eq_left (mul_nonneg (hk i) hd.le), row i hi]
    exact le_max_left _ _
  · rw [if_neg hd, zero_mul, max_eq_right (mul_nonpos_of_nonneg_of_nonpos (hk i)
      (le_of_not_gt hd)), zero_add]
    exact le_max_right _ _

/-- Residual on the original equations, with no injection equation
at a pressure port. -/
def residual (free : Finset N) (k source base a : N → ℝ) (i : N) : ℝ :=
  if i ∈ free then source i - outflow G a i - k i * (a i - base i) else 0

/-- Rate enclosure for each compliant node, with the lower and upper
sums formed separately. Either endpoint is safe to use for a monotone
test of the final volume with a positive time step. -/
theorem enclosure {source base pin : N → ℝ}
    (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S) (hk : ∀ i, 0 ≤ k i)
    (sol : Solves G free k source base pin p)
    (pins : ∀ i ∉ free, a i = pin i) {j : N} (hj : j ∈ S) :
    let r := residual G free k source base a
    let t := k j * (a j - base j)
    t - (∑ i ∈ S, max (-r i) 0) ≤ k j * (p j - base j) ∧
      k j * (p j - base j) ≤ t + ∑ i ∈ S, max (r i) 0 := by
  let r := residual G free k source base a
  have zero : ∀ i ∉ free, (p-a) i = 0 := by
    intro i hi
    have pi := sol i
    rw [if_neg hi] at pi
    simp [pi, pins i hi]
  have row : ∀ i ∈ free, system G free k (p-a) i = r i := by
    intro i hi
    rw [map_sub, (linear_equations G).mp sol, Pi.sub_apply, system_apply]
    simp only [r, residual, rhs, if_pos hi]
    ring
  have upper := positive G (r := r) closed hk zero (by
    intro i hi
    simpa only [system_apply, if_pos hi] using row i hi)
  have lower := positive G (r := fun i => -r i) (free := free) (d := -(p-a)) closed hk
    (by intro i hi; simp [zero i hi]) (by
      intro i hi
      have h : system G free k (-(p-a)) i = -r i := by
        rw [map_neg, Pi.neg_apply, row i hi]
      simpa only [system_apply, if_pos hi] using h)
  have one {b : N → ℝ} : b j ≤ ∑ i ∈ S, max (b i) 0 :=
    (le_max_left _ _).trans (Finset.single_le_sum (fun i _ => le_max_right _ _) hj)
  have h₁ := (one (b := fun i => k i * (p-a) i)).trans upper
  have h₂ := (one (b := fun i => k i * (-(p-a)) i)).trans lower
  simp only [Pi.neg_apply, Pi.sub_apply] at h₁ h₂
  dsimp only
  change _ - (∑ i ∈ S, max (-r i) 0) ≤ _ ∧ _ ≤ _ + ∑ i ∈ S, max (r i) 0
  constructor <;> linarith only [h₁, h₂]

/-- In a component without a pressure port and with just one compliant
node, balance gives the exact wall rate independently of all pressures. -/
theorem sole_wall {source base pin : N → ℝ} {j : N} (hj : j ∈ S)
    (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S) (noPort : S ⊆ free)
    (rigid : ∀ i ∈ S, i ≠ j → k i = 0) (sol : Solves G free k source base pin p) :
    k j * (p j - base j) = ∑ i ∈ S, source i := by
  have total : ∑ i ∈ S, (outflow G p i + k i * (p i - base i)) =
      ∑ i ∈ S, source i := by
    refine Finset.sum_congr rfl fun i hi => ?_
    simpa only [if_pos (noPort hi)] using sol i
  rw [Finset.sum_add_distrib, closed_outflow G p closed, zero_add,
    Finset.sum_eq_single_of_mem j hj (by intro i hi ne; rw [rigid i hi ne, zero_mul])] at total
  exact total

/-- For a single sealed wall without injection or drag, the residual is
the negative of the trial rate t. The enclosing interval runs from zero
to t, in either order. Both endpoints pass an absolute rate tolerance
exactly when the following pressure condition holds. -/
theorem sealed_test {h C : ℝ} (hh : 0 < h) (hc : 0 < C) (err tol : ℝ) :
    let t := err / (h / (2*C))
    max |t - max t 0| |t + max (-t) 0| ≤ tol ↔ 2*C*|err| ≤ h*tol := by
  have id (t : ℝ) : max |t - max t 0| |t + max (-t) 0| = |t| := by
    rcases le_total 0 t with h₀ | h₀
    · rw [max_eq_left h₀, max_eq_right (neg_nonpos.mpr h₀),
        sub_self, abs_zero, add_zero, max_eq_right (abs_nonneg _)]
    · rw [max_eq_right h₀, max_eq_left (neg_nonneg.mpr h₀),
        sub_zero, add_neg_cancel, abs_zero, max_eq_left (abs_nonneg _)]
  dsimp only
  rw [id, abs_div, abs_of_pos (by positivity : 0 < h / (2*C)),
    div_le_iff₀ (by positivity), ← mul_div_assoc, le_div_iff₀ (by positivity)]
  ring_nf

/-- The static pressure from 58.7 mL, 42.7 mL and 1.35 mL/kPa is
320000/27 Pa. For the given binary64 pressure the scaled discrepancy
at one second is 15625 / 2^34 pL/s. -/
theorem sealed_witness :
    let p := (6515624460894815 : ℝ) / 549755813888
    let target := ((58700000000 : ℝ) - 42700000000) / 1350000
    target = 320000 / 27 ∧
      2*1350000*|p - target| = 15625 / 2^34 ∧
      1 / 10^10 < 2*1350000*|p - target| := by
  norm_num
  rw [abs_of_pos (by positivity)]
  norm_num

end
end CellsProofs.Tissue.TubeCertificate

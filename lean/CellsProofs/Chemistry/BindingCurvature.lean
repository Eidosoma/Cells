import CellsProofs.Chemistry.BindingResponse

/-! # Normalization and curvature of rapid binding

Test the matrix on a specified direction, including the weak direction
of two competing releases. All arithmetic here is real. The final example
uses the entries of a stored matrix as exact dyadics. -/

namespace CellsProofs.Chemistry.BindingCurvature

open scoped Matrix
open BindingResponse
noncomputable section

section Moments
variable {F : Type*} [Fintype F]

/-- Unlike the exact form fractions, stored probabilities need not add to one. -/
theorem defect (p g : F → ℝ) (m : ℝ) (hm : m = ∑ i, p i * g i) :
    (∑ i, p i * (g i)^2) - m^2 =
      (∑ i, p i * (g i - m)^2) + (1 - ∑ i, p i) * m^2 := by
  have expand (i : F) : p i * (g i - m)^2 =
      p i * g i ^ 2 - p i * g i * (2*m) + p i * m^2 := by ring
  simp_rw [expand]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
    ← Finset.sum_mul, ← hm]
  ring

/-- A loss of positivity in this scalar expression requires excess mass.
Additional rounding in a stored matrix is a separate source of error. -/
theorem raw_nonneg (p g : F → ℝ) (hp : ∀ i, 0 ≤ p i) (mass : ∑ i, p i ≤ 1) :
    0 ≤ (∑ i, p i * (g i)^2) - (∑ i, p i * g i)^2 := by
  rw [defect p g _ rfl]
  exact add_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _))
    (mul_nonneg (sub_nonneg.mpr mass) (sq_nonneg _))

end Moments

/-- Every nonzero direction tests a necessary condition on the exact
response. A nonpositive witness is enough to rule out positive definiteness. -/
theorem positive {B L : Type*} [Fintype L] [DecidableEq L] [Fintype B]
    {F : B → Type*} [∀ i, Fintype (F i)] [∀ i, Nonempty (F i)]
    (x : L → ℝ) (hx : ∀ j, 0 < x j) (T : B → ℝ) (hT : ∀ i, 0 ≤ T i)
    (a : (i : B) → F i → ℝ) (n : (i : B) → F i → L → ℝ)
    (v : L → ℝ) (hv : v ≠ 0) :
    0 < dotProduct v (response x T a n *ᵥ v) := by
  simpa using (response_posDef x hx T hT a n).2 v hv

/-- Base count zero and two alternatives that each release one copy.
The two form weights p and q here are supplied separately. -/
def exclusive (x y p q : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![x+p-p*p, -p*q; -p*q, y+q-q*q]

def common (H : Matrix (Fin 2) (Fin 2) ℝ) : ℝ :=
  dotProduct ![1,1] (H *ᵥ ![1,1])

/-- Evaluate the quadratic form on the common direction by summing the entries. -/
theorem common_entries (H : Matrix (Fin 2) (Fin 2) ℝ) :
    common H = H 0 0 + H 0 1 + H 1 0 + H 1 1 := by
  simp [common, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  ring

/-- Releasing either ligand shifts this direction by the same amount. -/
theorem two_releases (x y p q : ℝ) :
    common (exclusive x y p q) = x + y + (p + q) * (1 - (p + q)) := by
  rw [common_entries]
  simp [exclusive]
  ring

/-- If the two dominant probabilities alone exceed one by more than the
free contribution, even exact subsequent operations give negative curvature. -/
theorem excess {x y p q : ℝ}
    (over : 1 + x + y < p + q) : common (exclusive x y p q) < 0 := by
  rw [two_releases]
  nlinarith [sq_nonneg (p + q - 1)]

/-- The four stored entries at log concentrations (−36,−37) on D589.
No assumption about how the rounding occurred is needed. -/
theorem stored :
    common !![7083691434263461 / 2^55, -7083691434263472 / 2^55;
              -7083691434263472 / 2^55, 7083691434263423 / 2^55] =
      -15 / 2^53 := by
  rw [common_entries]
  norm_num

end
end CellsProofs.Chemistry.BindingCurvature

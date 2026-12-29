import CellsProofs.Chemistry.BindingResponse
import Mathlib.LinearAlgebra.Matrix.Adjugate

/-! # A choice of coordinates for the binding response

Replace one coordinate axis by a fixed direction w before forming the
matrix. Compare det H divided by the product of its diagonal entries.
This quantity is invariant under independent nonzero rescaling of the
axes. It is a diagnostic of linear dependence, not a condition number.
The identities hold in exact arithmetic. -/

namespace CellsProofs.Chemistry.BindingPivot

open Matrix
open scoped Matrix
noncomputable section

variable {L : Type*} [Fintype L] [DecidableEq L]

def basis (w : L → ℝ) (j : L) : Matrix L L ℝ := (1 : Matrix L L ℝ).updateCol j w

def inBasis (H : Matrix L L ℝ) (w : L → ℝ) (j : L) : Matrix L L ℝ :=
  (basis w j)ᵀ * (H * basis w j)

def ratio (H : Matrix L L ℝ) : ℝ := H.det / ∏ i, H i i

theorem det_basis (w : L → ℝ) (j : L) : (basis w j).det = w j := by
  rw [basis, ← cramer_apply, cramer_one]
  rfl

theorem det_inBasis (H : Matrix L L ℝ) (w : L → ℝ) (j : L) :
    (inBasis H w j).det = (w j)^2 * H.det := by
  rw [inBasis, det_mul, det_mul, det_transpose, det_basis]
  ring

/-- Changing coordinates after storing a matrix with negative determinant
cannot restore a positive determinant. -/
theorem negative {H : Matrix L L ℝ} (bad : H.det < 0)
    {w : L → ℝ} {j : L} (valid : w j ≠ 0) : (inBasis H w j).det < 0 := by
  rw [det_inBasis]
  exact mul_neg_of_pos_of_neg (sq_pos_of_ne_zero valid) bad

theorem replaced (H : Matrix L L ℝ) (w : L → ℝ) (j : L) :
    inBasis H w j j j = dotProduct w (H *ᵥ w) := by
  simp only [inBasis, Matrix.mul_apply, Matrix.transpose_apply, basis, updateCol_self,
    Matrix.mulVec, dotProduct]

theorem retained (H : Matrix L L ℝ) (w : L → ℝ) {j i : L} (other : i ≠ j) :
    inBasis H w j i i = H i i := by
  simp [inBasis, Matrix.mul_apply, basis, Matrix.one_apply, other]

private theorem diag_pos {H : Matrix L L ℝ} (hp : H.PosDef) (j : L) : 0 < H j j := by
  have nz : Pi.single j (1:ℝ) ≠ (0 : L → ℝ) := by
    intro h
    simpa using congrFun h j
  simpa [Matrix.mulVec_single_one] using hp.2 (Pi.single j 1) nz

theorem ratio_inBasis {H : Matrix L L ℝ} (hp : H.PosDef)
    (w : L → ℝ) (j : L) :
    ratio (inBasis H w j) = ratio H / dotProduct w (H *ᵥ w) * ((w j)^2 * H j j) := by
  have eq : (∏ i ∈ Finset.univ.erase j, inBasis H w j i i) =
      ∏ i ∈ Finset.univ.erase j, H i i :=
    Finset.prod_congr rfl fun i hi => retained H w (Finset.mem_erase.mp hi).1
  unfold ratio
  rw [det_inBasis, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j),
      ← Finset.mul_prod_erase Finset.univ (fun i => H i i) (Finset.mem_univ j),
      replaced, eq]
  have nz := (diag_pos hp j).ne'
  simp only [div_eq_mul_inv, _root_.mul_inv_rev]
  conv_lhs => rw [← mul_one ((w j)^2 * H.det * _), ← mul_inv_cancel₀ nz]
  ring

/-- For fixed w, comparing candidate columns requires only one diagonal
entry per candidate. No determinant or inverse is needed for the ordering. -/
theorem compare {H : Matrix L L ℝ} (hp : H.PosDef)
    {w : L → ℝ} (hw : w ≠ 0) (i j : L) :
    ratio (inBasis H w i) ≤ ratio (inBasis H w j) ↔
      (w i)^2 * H i i ≤ (w j)^2 * H j j := by
  have hpos : 0 < ratio H := div_pos hp.det_pos (Finset.prod_pos fun k _ => diag_pos hp k)
  have ray : 0 < dotProduct w (H *ᵥ w) := by simpa using hp.2 w hw
  rw [ratio_inBasis hp, ratio_inBasis hp, mul_le_mul_left (div_pos hpos ray)]

/-- Specialize to the physical response matrix for a collection of binding sites. -/
theorem binding {B : Type*} [Fintype B] {F : B → Type*}
    [∀ b, Fintype (F b)] [∀ b, Nonempty (F b)]
    (x : L → ℝ) (hx : ∀ i, 0 < x i) (T : B → ℝ) (hT : ∀ b, 0 ≤ T b)
    (a : (b : B) → F b → ℝ) (n : (b : B) → F b → L → ℝ)
    {w : L → ℝ} (hw : w ≠ 0) (i j : L) :
    let H := BindingResponse.response x T a n
    ratio (inBasis H w i) ≤ ratio (inBasis H w j) ↔
      (w i)^2 * H i i ≤ (w j)^2 * H j j :=
  compare (BindingResponse.response_posDef x hx T hT a n) hw i j

/-- A pair contributes a nonnegative amount to twice the quadratic form.
It can vanish only when the second coordinate is zero. -/
private theorem edge {a b c : ℝ} (ha : 0 < a) (gap : 4*c^2 < a*b) (x y : ℝ) :
    0 ≤ a*x^2 + b*y^2 + 4*c*x*y ∧ (a*x^2 + b*y^2 + 4*c*x*y ≤ 0 → y = 0) := by
  have id : a * (a*x^2 + b*y^2 + 4*c*x*y) =
      (a*x + 2*c*y)^2 + (a*b - 4*c^2)*y^2 := by ring
  constructor
  · apply nonneg_of_mul_nonneg_right _ ha
    rw [id]
    exact add_nonneg (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr gap.le) (sq_nonneg _))
  · intro small
    by_contra hy
    have pos := mul_pos (sub_pos.mpr gap) (sq_pos_of_ne_zero hy)
    have bad := mul_nonpos_of_nonneg_of_nonpos ha.le small
    rw [id] at bad
    exact (not_lt.mpr bad) (add_pos_of_nonneg_of_pos (sq_nonneg _) pos)

/-- A sufficient test for a whole interval of real symmetric matrices.
Bound each diagonal below by d and each cross entry in magnitude by e.
Splitting twice the form among three pairs proves strict positivity.
Failure of the inequalities alone gives no negative witness. -/
theorem interval_posDef {H : Matrix (Fin 3) (Fin 3) ℝ} (sym : H.IsHermitian)
    (d : Fin 3 → ℝ) (e : Fin 3 → Fin 3 → ℝ) (pos : ∀ i, 0 < d i)
    (diag : ∀ i, d i ≤ H i i) (off : ∀ i j, i ≠ j → |H i j| ≤ e i j)
    (gap : ∀ i j, i ≠ j → 4*(e i j)^2 < d i * d j) : H.PosDef := by
  have flip (i j : Fin 3) : H j i = H i j := by simpa using sym.apply i j
  refine ⟨sym, fun x hx => ?_⟩
  have pair (i j : Fin 3) (ne : i ≠ j) :=
    edge (a := H i i) (b := H j j) (c := H i j) ((pos i).trans_le (diag i)) (calc
      4 * H i j ^ 2 = 4 * |H i j| ^ 2 := by rw [sq_abs]
      _ ≤ 4 * (e i j)^2 := by
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (off i j ne) 2)
          (by norm_num)
      _ < d i * d j := gap i j ne
      _ ≤ _ := mul_le_mul (diag i) (diag j) (pos j).le ((pos i).le.trans (diag i))) (x i) (x j)
  have p := pair 0 1 (by decide)
  have q := pair 1 2 (by decide)
  have r := pair 2 0 (by decide)
  by_contra! low
  simp only [star_trivial, Matrix.mulVec, dotProduct, Fin.sum_univ_three] at low
  rw [flip 0 1, flip 1 2, flip 2 0] at low
  apply hx
  have x0 := r.2 (by linarith only [low, p.1, q.1])
  have x1 := p.2 (by linarith only [low, q.1, r.1])
  have x2 := q.2 (by linarith only [low, r.1, p.1])
  funext i
  fin_cases i <;> assumption

end
end CellsProofs.Chemistry.BindingPivot

import CellsProofs.Chemistry.BindingResolution

/-! # What the inverse retains of a weak common response

For two exclusive releases, the row sums a,b are positive and the
off-diagonal is −c. Even if a and b disappear when storing the response,
the sum of the four inverse entries can retain useful information.
The reciprocal estimate is biased when a and b differ. -/

namespace CellsProofs.Chemistry.BindingCommonMode

open BindingCurvature BindingResolution Real
open scoped Matrix
noncomputable section

def block (c a b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![c+a, -c; -c, c+b]

def cross (x y : ℝ) : ℝ := x*y/(x+y+x*y)^2

/-- The unoccupied form contributes a positive term to each row sum. -/
theorem releases {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    ∃ a b : ℝ, 0 < a ∧ 0 < b ∧ exactMatrix x y = block (cross x y) a b := by
  have hz : 0 < x+y+x*y := by positivity
  refine ⟨x + y * (x*y) / (x+y+x*y)^2, y + x * (x*y) / (x+y+x*y)^2,
    by positivity, by positivity, ?_⟩
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [exactMatrix, exclusive, cross, block] <;> field_simp <;> ring

variable {a b c : ℝ}

theorem sum_block (c a b : ℝ) : common (block c a b) = a+b := by
  simp [common_entries, block]
  ring

/-- Invert in exact arithmetic before taking the four-entry sum. -/
theorem sum_inverse (hc : 0 < c) (ha : 0 < a) (hb : 0 < b) :
    common (block c a b)⁻¹ = (4*c+a+b)/(c*(a+b)+a*b) := by
  let d := c*(a+b)+a*b
  have hd : 0 < d := by unfold d; positivity
  have eq : (block c a b)⁻¹ = !![(c+b)/d, c/d; c/d, (c+a)/d] := by
    apply Matrix.inv_eq_right_inv
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [block, d, Matrix.mul_apply, Fin.sum_univ_two] <;> field_simp <;> ring
  rw [eq, common_entries]
  change (c+b)/d + c/d + c/d + (c+a)/d = _ / d
  ring

/-- The absolute bias is quadratic in the difference of the row sums.
The estimate coincides with the response for symmetric rows. -/
theorem gap (hc : 0 < c) (ha : 0 < a) (hb : 0 < b) :
    common (block c a b) - 4 / common (block c a b)⁻¹ =
      (a-b)^2 / (4*c+a+b) := by
  rw [sum_block, sum_inverse hc ha hb, div_div_eq_mul_div]
  field_simp
  ring

theorem below (hc : 0 < c) (ha : 0 < a) (hb : 0 < b) {δ : ℝ}
    (small : a+b ≤ δ*(4*c)) :
    let r := common (block c a b)
    let s := common (block c a b)⁻¹
    0 < s ∧ 0 ≤ r - 4/s ∧ r - 4/s ≤ δ*r := by
  dsimp only
  rw [gap hc ha hb, sum_inverse hc ha hb, sum_block]
  refine ⟨by positivity, by positivity, ?_⟩
  rw [div_le_iff₀ (by positivity)]
  have hd : 0 < δ := pos_of_mul_pos_left ((add_pos ha hb).trans_le small) (by positivity)
  calc
    _ ≤ (a+b)*(a+b) := by nlinarith [mul_pos ha hb]
    _ ≤ δ*(4*c)*(a+b) := mul_le_mul_of_nonneg_right small (by positivity)
    _ ≤ δ*(a+b)*(4*c+a+b) := by
      linarith only [mul_nonneg hd.le (sq_nonneg (a+b))]

/-- At the two fixed low-concentration inputs the true common response
is below half a tick. The cross-entry test is on the exact magnitude. -/
theorem weak {u v : ℝ} (hu : u ≤ -40) (hv : v ≤ -40)
    (hc : 1/8 < cross (exp u) (exp v)) :
    let H := exactMatrix (exp u) (exp v)
    0 < common H⁻¹ ∧ 0 ≤ common H - 4 / common H⁻¹ ∧
      common H - 4 / common H⁻¹ ≤ (1/2^55)*common H := by
  obtain ⟨a,b,ha,hb,eq⟩ := releases (exp_pos u) (exp_pos v)
  have hq := (sub_tick hu hv).2
  rw [eq, sum_block] at hq
  dsimp only
  rw [eq]
  exact below (by linarith) ha hb (by linarith)

/-- Propagate an observed relative error in the inverse sum. Both sums
and the reciprocal in this statement use real arithmetic. -/
theorem transfer {r s observed ε δ : ℝ}
    (hr : 0 < r) (hs : 0 < s) (bias : 0 ≤ r - 4/s ∧ r - 4/s ≤ δ*r)
    (he : 0 ≤ ε) (small : ε < 1) (err : |observed-s| ≤ ε*s) :
    0 < observed ∧ |4/observed - r| ≤ (ε+δ)/(1-ε)*r := by
  have hm : 0 < 1-ε := sub_pos.mpr small
  have low : (1-ε)*s ≤ observed := by linarith only [(abs_le.mp err).1]
  have hp := (mul_pos hm hs).trans_le low
  have hd := nonneg_of_mul_nonneg_left (bias.1.trans bias.2) hr
  have aux : |r*s - 4| ≤ δ*r*s := by
    rw [show r*s-4 = (r-4/s)*s by field_simp, abs_of_nonneg (mul_nonneg bias.1 hs.le)]
    exact mul_le_mul_of_nonneg_right bias.2 hs.le
  refine ⟨hp, ?_⟩
  rw [div_sub' hp.ne', abs_div, abs_of_pos hp, div_le_iff₀ hp, abs_sub_comm]
  calc
    _ = |r*(observed-s) + (r*s-4)| := by ring_nf
    _ ≤ |r*(observed-s)| + |r*s-4| := abs_add_le _ _
    _ ≤ r*(ε*s) + δ*r*s := by
      rw [abs_mul, abs_of_pos hr]
      exact add_le_add (mul_le_mul_of_nonneg_left err hr.le) aux
    _ = (ε+δ)/(1-ε)*r*((1-ε)*s) := by field_simp; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left low (by positivity)

end
end CellsProofs.Chemistry.BindingCommonMode

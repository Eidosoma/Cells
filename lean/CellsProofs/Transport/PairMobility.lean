import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! # Two spherical sites and projection of a mobility solve (D606)

Take radii a ≥ b > 0 and separation d > 0. Divide the translational
mobility by the common positive Stokes factor 1/(6πη). In a frame along
the line of centers the transverse and longitudinal channels each couple
two scalar forces. The general many-site projection below assumes a
positive-definite mobility. Pairwise positivity alone does not imply it.
-/

namespace CellsProofs.Transport.PairMobility

/-- Outside contact, write the cross terms with a common denominator.
The upper bound uses 2d³ - 3ad² + a(a²+b²) = (d-a)²(2d+a) + ab². -/
theorem separate {a b d : ℝ} (hb : 0 < b) (order : b ≤ a) (far : a+b ≤ d) :
    let t := (3*d^2 + a^2 + b^2) / (4*d^3)
    let l := (3*d^2 - a^2 - b^2) / (2*d^3)
    0 < t ∧ t ≤ l ∧ l < 1/a := by
  have ha := hb.trans_le order
  have hd := (add_pos ha hb).trans_le far
  dsimp only
  refine ⟨by positivity, ?_, ?_⟩
  · have h : a^2+b^2 ≤ d^2 := by nlinarith [mul_pos ha hb]
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith only [mul_le_mul_of_nonneg_right h (show 0 ≤ d^3 by positivity)]
  · rw [div_lt_div_iff₀ (by positivity) ha]
    have h : 0 < (d-a)^2*(2*d+a) + a*b^2 := by positivity
    linarith only [h]

/-- Between internal and external contact. The longitudinal gap above
the transverse coefficient is a square. Its own gap below 1/a has the
positive numerator 2(d-a+b)³(3d+a-b). -/
theorem overlap {a b d : ℝ} (hb : 0 < b) (order : b ≤ a)
    (inside : a-b < d) (outside : d ≤ a+b) :
    let w := 32*a*b*d^3
    let t := 16*d^3*(a+b) - ((a-b)^2 + 3*d^2)^2
    let l := t + 3*((a-b)^2 - d^2)^2
    0 < t/w ∧ t/w ≤ l/w ∧ l/w < 1/a := by
  have ha := hb.trans_le order
  have diff := sub_nonneg.mpr order
  have hd := diff.trans_lt inside
  have hw : 0 < 32*a*b*d^3 := by positivity
  dsimp only
  refine ⟨div_pos (sub_pos.mpr ?_) hw, div_le_div_of_nonneg_right
    (le_add_of_nonneg_right (by positivity)) hw.le, ?_⟩
  · have q : (a-b)^2 + 3*d^2 < 4*d^2 := by nlinarith
    have p := pow_lt_pow_left₀ q (by positivity) (by decide : (2:ℕ) ≠ 0)
    linarith only [p, mul_le_mul_of_nonneg_left outside (show 0 ≤ 16*d^3 by positivity)]
  · rw [div_lt_div_iff₀ hw ha]
    have gap : 0 < 2*a*(d-(a-b))^3*(3*d+(a-b)) := by
      have := sub_pos.mpr inside
      positivity
    linarith only [gap]

/-- At internal contact and within the larger site, the normalized
cross coefficient equals the smaller self mobility. -/
theorem included {a b d : ℝ} (hb : 0 < b) (hd : 0 < d) (h : d ≤ a-b) :
    0 < 1/a ∧ 1/a < 1/b := by
  have ha : b < a := by linarith
  exact ⟨by have := hb.trans ha; positivity, one_div_lt_one_div_of_lt hb ha⟩

/-- In each mode the two-site power is positive for every nonzero
force pair, including opposite forces and the inclusion equality. -/
theorem mode_power {a b k : ℝ} (hk : 0 < k) (small : k ≤ 1/a)
    (strict : k < 1/b) (x y : ℝ) (nonzero : x ≠ 0 ∨ y ≠ 0) :
    0 < x^2 * (1/a) + 2*k*x*y + y^2 * (1/b) := by
  rw [show x^2 * (1/a) + 2*k*x*y + y^2 * (1/b) =
      k*(x+y)^2 + (1/a-k)*x^2 + (1/b-k)*y^2 by ring]
  have := sub_nonneg.mpr small
  have := sub_pos.mpr strict
  by_cases hy : y = 0
  · subst y
    have hx := nonzero.resolve_right (by simp)
    simp only [add_zero, zero_pow (by decide : (2:ℕ) ≠ 0), mul_zero]
    positivity
  · positivity

/-- The first axis is longitudinal. The two remaining axes share the
transverse coefficient. Restore the positive Stokes scale. -/
theorem pair_power {a b t l scale : ℝ} (ht : 0 < t) (hl : t ≤ l)
    (small : l ≤ 1/a) (strict : l < 1/b) (hs : 0 < scale)
    (x y : Fin 3 → ℝ) (nonzero : ∃ i, x i ≠ 0 ∨ y i ≠ 0) :
    0 < scale * ∑ i, ((x i)^2 * (1/a) + 2*(if i = 0 then l else t)*x i*y i +
      (y i)^2 * (1/b)) := by
  have pos (i : Fin 3) (h : x i ≠ 0 ∨ y i ≠ 0) :
      0 < (x i)^2 * (1/a) + 2*(if i = 0 then l else t)*x i*y i +
        (y i)^2 * (1/b) := by
    split
    · exact mode_power (ht.trans_le hl) small strict _ _ h
    · exact mode_power ht (hl.trans small) (hl.trans_lt strict) _ _ h
  obtain ⟨j, hj⟩ := nonzero
  refine mul_pos hs (Finset.sum_pos' (fun i _ => ?_) ⟨j, Finset.mem_univ _, pos j hj⟩)
  by_cases h : x i ≠ 0 ∨ y i ≠ 0
  · exact (pos i h).le
  push_neg at h
  simp [h]

open Matrix
open scoped Matrix

variable {I G : Type*} [Fintype I] [DecidableEq I] [Fintype G]
variable {M : Matrix I I ℝ}

/-- Positive semidefiniteness permits redundant columns of J. -/
theorem project (h : M.PosDef) (J : Matrix I G ℝ) :
    (Jᴴ * M⁻¹ * J).PosSemidef :=
  h.inv.posSemidef.conjTranspose_mul_mul_same J

theorem independent (h : M.PosDef) (J : Matrix I G ℝ) (rank : Function.Injective J.mulVec) :
    (Jᴴ * M⁻¹ * J).PosDef :=
  h.inv.conjTranspose_mul_mul_same rank

/-- The power of a generalized motion equals the site power times the
number of identical copies. Except for motions annihilated by J, this
power is strictly positive. -/
theorem power (h : M.PosDef) (J : Matrix I G ℝ) (v : G → ℝ)
    {copies : ℝ} (hc : 0 < copies) :
    let y := J *ᵥ v
    let p := copies * (star v ⬝ᵥ ((Jᴴ * M⁻¹ * J) *ᵥ v))
    p = copies * (star y ⬝ᵥ (M⁻¹ *ᵥ y)) ∧ 0 ≤ p ∧ (p = 0 ↔ y = 0) := by
  dsimp only
  rw [Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec,
    ← star_mulVec]
  refine ⟨rfl, ?_⟩
  by_cases hy : J *ᵥ v = 0
  · simp [hy]
  · have pos := mul_pos hc (h.inv.2 _ hy)
    exact ⟨pos.le, iff_of_false pos.ne' hy⟩

end CellsProofs.Transport.PairMobility

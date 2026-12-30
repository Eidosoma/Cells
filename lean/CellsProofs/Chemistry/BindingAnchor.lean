import CellsProofs.Chemistry.BindingResponse

/-! # Projecting a binding response before rounding the matrix

For one binder, g gives the signed count of each form along a fixed direction.
Weights p can be nonnegative stored numbers whose sum S differs from one.
The arithmetic below is real. No error bound for the formation of p or
rounding of intermediate products is assumed here. -/

namespace CellsProofs.Chemistry.BindingAnchor

open BindingEnsemble BindingResponse

noncomputable section
variable {F : Type*} [Fintype F]

/-- Weighted squared distance from a chosen center. -/
def scatter (p g : F → ℝ) (m : ℝ) : ℝ := ∑ i, p i * (g i - m)^2

/-- Translate by the anchor count before taking a weighted first moment. -/
def anchored (p g : F → ℝ) (j : F) : ℝ :=
  let d := fun i => g i - g j
  scatter p d (∑ i, p i * d i)

theorem translated (p g : F → ℝ) (j : F) (b : ℝ) :
    anchored p (fun i => g i + b) j = anchored p g j := by
  simp [anchored]

private theorem affine (p g : F → ℝ) (m a b : ℝ)
    (h : ∑ i, p i * g i = (∑ i, p i) * m) :
    (∑ i, p i * (a * (g i - m) + b)^2) =
      a^2 * scatter p g m + (∑ i, p i) * b^2 := by
  have term (i : F) : p i * (a * (g i - m) + b)^2 =
      a^2 * (p i * (g i - m)^2) + (p i * g i - p i * m) * (2*a*b) +
        p i * b^2 := by ring
  simp_rw [term]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, ← Finset.sum_mul, Finset.sum_sub_distrib,
      ← Finset.sum_mul, h]
  simp [scatter]

/-- The excess over scatter at the normalized mean is quadratic in S − 1. -/
theorem identity (p g : F → ℝ) (j : F) (m : ℝ)
    (h : ∑ i, p i * g i = (∑ i, p i) * m) :
    anchored p g j = scatter p g m +
      ((∑ i, p i) - 1)^2 * ((∑ i, p i) * (g j - m)^2) := by
  let s := ∑ i, p i
  have first : ∑ i, p i * (g i - g j) = s * (m - g j) := by
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h]
    rfl
  have term (i : F) : g i - g j - s * (m - g j) =
      1 * (g i - m) + (s - 1) * (g j - m) := by ring
  unfold anchored
  dsimp only
  rw [first]
  unfold scatter
  simp_rw [term]
  rw [affine p g m 1 _ h]
  unfold scatter s
  ring

/-- If the anchor carries at least a 1/(r+1) share, its squared deviation
times S is at most r times the scatter. Equality holds when the share is exact and
all other positive-weight forms have the same projected count. -/
theorem distance_bound (p g : F → ℝ) (hp : ∀ i, 0 ≤ p i) (j : F) (m r : ℝ)
    (hr : 0 < r) (share : ∑ i, p i ≤ (r + 1) * p j)
    (h : ∑ i, p i * g i = (∑ i, p i) * m) :
    (∑ i, p i) * (g j - m)^2 ≤ r * scatter p g m := by
  have single : p j * (r * (g j - m) + (g j - m))^2 ≤
      ∑ i, p i * (r * (g i - m) + (g j - m))^2 :=
    Finset.single_le_sum (f := fun i => p i * (r * (g i - m) + (g j - m))^2)
      (fun i _ => mul_nonneg (hp i) (sq_nonneg _)) (Finset.mem_univ j)
  rw [affine p g m r _ h] at single
  have hmul := mul_le_mul_of_nonneg_right share (show 0 ≤ (r+1)*(g j-m)^2 by positivity)
  apply le_of_mul_le_mul_left _ hr
  linarith only [hmul, single]

theorem relative_bound (p g : F → ℝ) (hp : ∀ i, 0 ≤ p i) (j : F) (m r : ℝ)
    (hr : 0 < r) (share : ∑ i, p i ≤ (r + 1) * p j)
    (h : ∑ i, p i * g i = (∑ i, p i) * m) :
    scatter p g m ≤ anchored p g j ∧
    anchored p g j ≤ (1 + r*((∑ i, p i) - 1)^2) * scatter p g m := by
  rw [identity p g j m h]
  constructor
  · exact le_add_of_nonneg_right (mul_nonneg (sq_nonneg _)
      (mul_nonneg (Finset.sum_nonneg fun i _ => hp i) (sq_nonneg _)))
  · have hh := mul_le_mul_of_nonneg_left (distance_bound p g hp j m r hr share h)
        (sq_nonneg ((∑ i, p i) - 1))
    linarith only [hh]

/-- Among N ≥ 2 forms the largest weight is enough to take r = N − 1. -/
theorem maximum_bound (p g : F → ℝ) (hp : ∀ i, 0 ≤ p i) (j : F) (m : ℝ)
    (hn : 1 < Fintype.card F) (top : ∀ i, p i ≤ p j)
    (h : ∑ i, p i * g i = (∑ i, p i) * m) :
    scatter p g m ≤ anchored p g j ∧
    anchored p g j ≤ (1 + (Fintype.card F - 1 : ℝ)*((∑ i, p i) - 1)^2) * scatter p g m := by
  apply relative_bound p g hp j m _ _ _ h
  · exact sub_pos.mpr (by exact_mod_cast hn)
  · rw [sub_add_cancel]
    simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => top i)

/-- The two-form constant is attained even by strictly positive weights. -/
theorem two_form_sharp (t : ℝ) :
    anchored (fun _ : Fin 2 => t) (fun i => if i = 0 then 0 else 1) 0 =
      (1 + (2*t - 1)^2) *
        scatter (fun _ : Fin 2 => t) (fun i => if i = 0 then 0 else 1) (1/2) := by
  simp [anchored, scatter, Fin.sum_univ_two]
  ring

section Exact
variable [Nonempty F]

private theorem normalized (a : F → ℝ) : (∑ i, fraction a i) = 1 := by
  have pos : 0 < ∑ i, Real.exp (a i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  simp [fraction, ← Finset.sum_div, pos.ne']

/-- At normalized exponential weights any anchor gives the derivative of the
projected mean. A constant floor b may be removed before differentiating. -/
theorem derivative (a g : F → ℝ) (j : F) (b : ℝ) :
    HasDerivAt (fun t => mean (fun i => a i + t * g i) (fun i => g i - b))
      (anchored (fraction a) g j) 0 := by
  have floor (z : F → ℝ) : mean z (fun i => g i - b) = mean z g - b := by
    simp only [mean, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
      normalized, one_mul]
  have h := (hasDerivAt_mean a g g 0).sub_const b
  simp only [zero_mul, add_zero] at h
  have m : ∑ i, fraction a i * g i = (∑ i, fraction a i) * mean a g := by
    rw [normalized, one_mul]
    rfl
  have ha : anchored (fraction a) g j =
      mean a (fun i => g i * g i) - mean a g * mean a g := by
    rw [identity _ _ _ _ m, normalized, covariance_eq_centered]
    simp [scatter, pow_two, mul_assoc]
  simp_rw [floor, ha]
  exact h

/-- One binder at fixed total T and an arbitrary additive offset in the
balance. Perturbing free logs by t w shifts each form's log weight by t g,
where g is its count projected on w. The positive free term is evaluated
before adding the projected variance. -/
theorem directional {L : Type*} [Fintype L] (u w : L → ℝ) (hw : w ≠ 0)
    (a g : F → ℝ) (j : F) {T : ℝ} (hT : 0 ≤ T) (b target : ℝ) :
    let f := fun t : ℝ => (∑ i, w i * Real.exp (u i + t * w i)) +
      T * mean (fun i => a i + t * g i) (fun i => g i - b) - target
    let q := (∑ i, Real.exp (u i) * (w i)^2) + T * anchored (fraction a) g j
    HasDerivAt f q 0 ∧ 0 < q := by
  dsimp only
  have one (i : L) : HasDerivAt (fun t => w i * Real.exp (u i + t * w i))
      (Real.exp (u i) * w i ^ 2) 0 := by
    convert ((((hasDerivAt_id (0 : ℝ)).mul_const (w i)).const_add (u i)).exp.const_mul
      (w i)) using 1
    simp
    ring
  constructor
  · exact ((HasDerivAt.sum (u := Finset.univ) (fun i _ => one i)).add
      ((derivative a g j b).const_mul T)).sub_const target
  · obtain ⟨k, hk⟩ : ∃ k, w k ≠ 0 := by
      by_contra! h
      exact hw (funext h)
    apply add_pos_of_pos_of_nonneg
    · exact Finset.sum_pos' (fun i _ => mul_nonneg (Real.exp_pos _).le (sq_nonneg _))
        ⟨k, Finset.mem_univ k, mul_pos (Real.exp_pos _) (sq_pos_of_ne_zero hk)⟩
    · apply mul_nonneg hT
      unfold anchored scatter
      exact Finset.sum_nonneg fun i _ => mul_nonneg
        (div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le))
        (sq_nonneg _)

end Exact

end

end CellsProofs.Chemistry.BindingAnchor

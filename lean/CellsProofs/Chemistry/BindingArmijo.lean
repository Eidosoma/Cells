import CellsProofs.Chemistry.BindingTrial

/-! # A finite Armijo ladder for a binding ensemble

For one connected component, bound the objective difference using the
response at the start of a trial. Center each binder's projected counts
before bounding the exponential remainder. This keeps the variance in
the estimate even when almost all forms move together. The calculation
uses reals throughout, including the final objective comparison. -/

namespace CellsProofs.Chemistry.BindingArmijo

open BindingEnsemble BindingResponse BindingEquilibrium BindingFeasibility
open scoped Matrix

noncomputable section

/-- The second-order tail bound gives a strict margin for testing
undamped steps. A coefficient of one here would lose that margin. -/
private theorem remainder {y : ℝ} (hy : |y| ≤ 1) :
    Real.exp y - 1 - y ≤ 3/4 * y^2 := by
  have h := (abs_le.mp (Real.exp_approx_end 1 2 y rfl hy)).2
  norm_num [Real.expNear, Finset.sum_range_succ, Nat.factorial, sq_abs] at h
  linarith only [h]

section Exponential

variable {F : Type*} [Fintype F] [Nonempty F]

private theorem part_pos (a : F → ℝ) : 0 < ∑ f, Real.exp (a f) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

private theorem prob (a : F → ℝ) (f : F) : 0 < fraction a f :=
  div_pos (Real.exp_pos _) (part_pos a)

private theorem norm (a : F → ℝ) : ∑ f, fraction a f = 1 := by
  simp only [fraction, ← Finset.sum_div, div_self (part_pos a).ne']

private theorem centered (a g : F → ℝ) :
    ∑ f, fraction a f * (g f - mean a g) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, norm, one_mul, mean, sub_self]

private theorem shifted (a g : F → ℝ) (h : ℝ) :
    (∑ f, Real.exp (a f + h * g f)) =
    (∑ f, Real.exp (a f)) * Real.exp (h * mean a g) *
      mean a (fun f => Real.exp (h * (g f - mean a g))) := by
  conv_rhs => arg 2; unfold mean
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun f _ => ?_
  rw [show a f + h * g f = a f + h * mean a g + h * (g f - mean a g) by ring,
    Real.exp_add, Real.exp_add, fraction]
  have den := part_pos a
  field_simp
  unfold mean
  ring

/-- Only changes relative to a binder's own mean enter the smallness condition. -/
theorem log_bound (a g : F → ℝ) (h : ℝ)
    (small : ∀ f, |h * (g f - mean a g)| ≤ 1) :
    Real.log (∑ f, Real.exp (a f + h * g f)) - Real.log (∑ f, Real.exp (a f)) ≤
      h * mean a g + (3/4 * h^2) * (mean a (fun f => g f * g f) - mean a g * mean a g) := by
  let E := fun f => Real.exp (h * (g f - mean a g))
  have pos : 0 < mean a E :=
    Finset.sum_pos (fun f _ => mul_pos (prob _ f) (Real.exp_pos _)) Finset.univ_nonempty
  have term (f) : fraction a f * E f ≤ fraction a f +
      h * (fraction a f * (g f - mean a g)) +
      (3/4 * h^2) * (fraction a f * (g f - mean a g) * (g f - mean a g)) := by
    have est := remainder (small f)
    unfold E
    linarith only [mul_le_mul_of_nonneg_left est (prob a f).le]
  have bound := Finset.sum_le_sum (s := Finset.univ) (fun f _ => term f)
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, norm, ← Finset.mul_sum,
    centered, mul_zero, add_zero, ← Finset.mul_sum, ← covariance_eq_centered] at bound
  rw [shifted, Real.log_mul (mul_pos (part_pos a) (Real.exp_pos _)).ne' pos.ne',
    Real.log_mul (part_pos a).ne' (Real.exp_pos _).ne', Real.log_exp]
  change Real.log _ + _ + Real.log (mean a E) - _ ≤ _
  change mean a E ≤ _ at bound
  linarith only [Real.log_le_sub_one_of_pos pos, bound]

private theorem center_le (a g : F → ℝ) (h : ℝ)
    (span : ∀ f i, |h * (g f - g i)| ≤ 1) (f : F) :
    |h * (g f - mean a g)| ≤ 1 := by
  have eq : h * (g f - mean a g) = ∑ i, fraction a i * (h * (g f - g i)) := by
    simp_rw [mul_left_comm (fraction a _) h, ← Finset.mul_sum]
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, norm, one_mul, mean]
  rw [eq]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  refine le_trans (b := ∑ i, fraction a i) ?_ (norm a).le
  refine Finset.sum_le_sum fun i _ => ?_
  rw [abs_mul, abs_of_pos (prob _ _)]
  exact mul_le_of_le_one_right (prob _ _).le (span f i)

end Exponential

variable {I B : Type*} [Fintype I] [Fintype B] {F : B → Type*}
  [∀ b, Fintype (F b)] [∀ b, Nonempty (F b)]

/-- Change of each form log weight per unit step. -/
def speed (n : I → ℤ) (d : I → ℝ) : ℝ :=
  dotProduct (fun i => (n i : ℝ)) d

private theorem affine (a : ℝ) (n : I → ℤ) (u d : I → ℝ) (h : ℝ) :
    logWeight a n (fun i => u i + h * d i) = logWeight a n u + h * speed n d := by
  simp [logWeight, speed, dotProduct, mul_add, Finset.sum_add_distrib, Finset.mul_sum,
    mul_left_comm, add_assoc]

omit [∀ b, Nonempty (F b)] in
private theorem pairing (T : B → ℝ) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (t u d : I → ℝ) :
    dotProduct (total T a n u - t) d =
      (∑ i, (Real.exp (u i) - t i) * d i) +
      ∑ b, T b * mean (fun f => logWeight (a b f) (n b f) u) (fun f => speed (n b f) d) := by
  simp only [dotProduct, Pi.sub_apply, total, add_sub_right_comm, add_mul,
    Finset.sum_add_distrib, Finset.sum_mul]
  congr 1
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro b _
  simp only [mean, speed, dotProduct, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  exact Finset.sum_comm

private theorem combine (A : B → Matrix I I ℝ) (d : I → ℝ) :
    dotProduct d ((∑ b, A b) *ᵥ d) = ∑ b, dotProduct d (A b *ᵥ d) := by
  have line (i) : ((∑ b, A b) *ᵥ d) i = ∑ b, (A b *ᵥ d) i := by
    simp only [Matrix.mulVec, dotProduct, Matrix.sum_apply, Finset.sum_mul]
    rw [Finset.sum_comm]
  change (∑ i, d i * ((∑ b, A b) *ᵥ d) i) = _
  simp_rw [line, Finset.mul_sum]
  exact Finset.sum_comm

variable [DecidableEq I]

/-- Same log weights and response as the binding equilibrium problem. -/
def curvature (T : B → ℝ) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (u : I → ℝ) : Matrix I I ℝ :=
  response (fun i => Real.exp (u i)) T (fun b f => logWeight (a b f) (n b f) u)
    (fun b f i => (n b f i : ℝ))

private theorem free_bound (t u d : I → ℝ) (h : ℝ) (small : ∀ i, |h * d i| ≤ 1) :
    (∑ i, (Real.exp (u i + h * d i) - t i * (u i + h * d i))) -
      (∑ i, (Real.exp (u i) - t i * u i)) ≤
      h * (∑ i, (Real.exp (u i) - t i) * d i) +
      (3/4 * h^2) * dotProduct d (Matrix.diagonal (fun i => Real.exp (u i)) *ᵥ d) := by
  simp only [dotProduct, Matrix.mulVec_diagonal, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  rw [Real.exp_add]
  have r := remainder (small i)
  linarith only [mul_le_mul_of_nonneg_left r (Real.exp_pos (u i)).le]

/-- A bound on the actual objective increment. It applies to several
binders with different sets of forms and arbitrary signed counts. -/
theorem increment (T : B → ℝ) (hT : ∀ b, 0 ≤ T b) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (t u d : I → ℝ) (h : ℝ)
    (small : ∀ i, |h * d i| ≤ 1)
    (form : ∀ b f g, |h * (speed (n b f) d - speed (n b g) d)| ≤ 1) :
    potential T a n t (fun i => u i + h * d i) - potential T a n t u ≤
      h * dotProduct (total T a n u - t) d + (3/4 * h^2) * dotProduct d (curvature T a n u *ᵥ d) := by
  rw [potential, potential, add_sub_add_comm, pairing, curvature, response, Matrix.add_mulVec,
    dotProduct_add, combine, mul_add, mul_add (3/4 * h^2), add_add_add_comm]
  refine add_le_add (free_bound t u d h small) ?_
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro b _
  let w := fun f => logWeight (a b f) (n b f) u
  let g := fun f => speed (n b f) d
  have step := log_bound w g h (center_le w g h (form b))
  simp_rw [affine]
  rw [BindingScale.project]
  change T b * Real.log (∑ f, Real.exp (w f + h * g f)) -
      T b * Real.log (∑ f, Real.exp (w f)) ≤ h * (T b * mean w g) +
      (3/4 * h^2) * (T b * (mean w (fun f => g f * g f) - mean w g * mean w g))
  linarith only [mul_le_mul_of_nonneg_left step (hT b)]

omit [DecidableEq I] in
private theorem count_bound (n : I → ℤ) (d : I → ℝ) (c : ℝ)
    (size : ∀ i, |c * d i| ≤ 4) (count : ∑ i, |(n i : ℝ)| ≤ 64) :
    |c / 512 * speed n d| ≤ 1/2 := by
  simp only [speed, dotProduct, Finset.mul_sum]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ i, |(n i : ℝ)| * (4/512) := by
      apply Finset.sum_le_sum
      intro i _
      rw [show c / 512 * ((n i : ℝ) * d i) = n i * (c * d i) / 512 by ring,
        abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 512)]
      linarith only [mul_le_mul_of_nonneg_left (size i) (abs_nonneg (n i : ℝ))]
    _ ≤ 1/2 := by rw [← Finset.sum_mul]; linarith only [count]

/-- The tenth candidate of a ladder starting at c and halving nine
times suffices when the negative slope covers half the curvature.
The count bound is per form, summed over held ligands. This result
concerns the ladder, with no assertion about a full-step override. -/
theorem tenth (T : B → ℝ) (hT : ∀ b, 0 ≤ T b) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (t u d : I → ℝ) (c : ℝ)
    (hc : 0 < c) (cap : c ≤ 1) (size : ∀ i, |c * d i| ≤ 4)
    (count : ∀ b f, ∑ i, |(n b f i : ℝ)| ≤ 64)
    (down : dotProduct (total T a n u - t) d < 0)
    (slope : dotProduct d (curvature T a n u *ᵥ d) ≤ -2 * dotProduct (total T a n u - t) d) :
    let h := c / 512
    let v := potential T a n t u
    let bound := v + (1/10000) * h * dotProduct (total T a n u - t) d
    potential T a n t (fun i => u i + h * d i) ≤ bound ∧ bound < v := by
  intro h v bound
  have small (i) : |h * d i| ≤ 1 := by
    rw [show h * d i = c * d i / 512 by unfold h; ring, abs_div,
      abs_of_pos (by norm_num : (0 : ℝ) < 512)]
    linarith only [size i]
  have span (b) (f g : F b) : |h * (speed (n b f) d - speed (n b g) d)| ≤ 1 := by
    rw [mul_sub]
    apply (abs_sub _ _).trans
    unfold h
    linarith only [count_bound _ _ _ size (count b f), count_bound _ _ _ size (count b g)]
  have inc := increment T hT a n t u d h small span
  have pos : 0 < h := div_pos hc (by norm_num)
  have left : 0 ≤ 9999/10000 - 3/2*h := by unfold h; linarith only [cap]
  have neg := mul_neg_of_pos_of_neg pos down
  unfold bound v
  constructor
  · linarith only [inc, mul_le_mul_of_nonneg_left slope (show 0 ≤ 3/4 * h^2 by positivity),
      mul_nonpos_of_nonneg_of_nonpos left neg.le]
  · linarith only [neg]

/-- A sufficient test for the small-step shortcut. Per binder, bound
the range of the changes in form log weights. Small ligand steps alone
do not impose this bound when the counts are large. -/
theorem full_step (T : B → ℝ) (hT : ∀ b, 0 ≤ T b) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (t u d : I → ℝ)
    (size : ∀ i, |d i| ≤ 1/4)
    (span : ∀ b f g, |speed (n b f) d - speed (n b g) d| ≤ 1)
    (down : dotProduct (total T a n u - t) d < 0)
    (slope : dotProduct d (curvature T a n u *ᵥ d) ≤ -5/4 * dotProduct (total T a n u - t) d) :
    let v := potential T a n t u
    let bound := v + (1/10000) * dotProduct (total T a n u - t) d
    potential T a n t (fun i => u i + d i) ≤ bound ∧ bound < v := by
  have small (i) : |1 * d i| ≤ 1 := by rw [one_mul]; linarith only [size i]
  have inc := increment T hT a n t u d 1 small (by simpa only [one_mul] using span)
  simp only [one_mul, one_pow, mul_one] at inc
  dsimp only
  constructor <;> linarith only [inc, slope, down]

/-- Join the response and solve tests to the ladder in physical
coordinates. Only their combined retained fraction needs to reach
one half. Binders may share ligands within this component. -/
theorem inexact (T : B → ℝ) (hT : ∀ b, 0 ≤ T b) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (t u z : I → ℝ) (c : ℝ)
    (P A : Matrix I I ℝ) {θ η : ℝ}
    (hc : 0 < c) (cap : c ≤ 1) (size : ∀ i, |c * (P *ᵥ z) i| ≤ 4)
    (count : ∀ b f, ∑ i, |(n b f i : ℝ)| ≤ 64)
    (storage : θ < 1) (solver : η < 1) (keep : 1/2 ≤ (1 - η) * (1 - θ)) :
    let R := Pᵀ * (curvature T a n u * P)
    let e := total T a n u - t
    let Q := dotProduct z (R *ᵥ z)
    let h := c / 512
    let bound := potential T a n t u + (1/10000) * h * dotProduct e (P *ᵥ z)
    0 < Q →
    |dotProduct z (A *ᵥ z) - Q| ≤ θ * Q →
    dotProduct z ((A *ᵥ z) + (Pᵀ *ᵥ e)) ≤ η * dotProduct z (A *ᵥ z) →
    potential T a n t (fun i => u i + h * (P *ᵥ z) i) ≤ bound ∧
    bound < potential T a n t u := by
  intro R e Q h bound pos err defect
  have down := BindingTrial.descent (R := R) (B := P) (e := e) pos storage solver err defect
  refine tenth T hT a n t u (P *ᵥ z) c hc cap size count (down.1.trans_lt down.2) ?_
  have change : Q = dotProduct (P *ᵥ z) (curvature T a n u *ᵥ (P *ᵥ z)) := by
    unfold Q R
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose,
      ← Matrix.mulVec_mulVec]
  rw [← change]
  change Q ≤ -2 * dotProduct e (P *ᵥ z)
  have d : dotProduct e (P *ᵥ z) ≤ -(1 - η) * (1 - θ) * Q := down.1
  linarith only [mul_le_mul_of_nonneg_right keep pos.le, d]

/-- The middle point of the three 65-form tests has an equilibrium.
All the intermediate forms count, even though their weights are small. -/
theorem ladder_equilibrium :
    ∃! u, total (fun _ : Unit => (3/1024 : ℝ))
      (fun _ (f : Fin 65) => if f = 0 then 0 else if f = 64 then 13/2 else -8)
      (fun _ f (_ : Unit) => (f.val : ℤ)) u = fun _ => 1 := by
  apply positive_totals_admit_equilibrium
  · intro b; norm_num
  · intro i; exact zero_lt_one
  · intro b; exact ⟨0, fun _ => rfl⟩

/-- Consequence of two interval inclusions for the scalar update.
The checker supplies the interval bounds separately by rational arithmetic.
Nothing is assumed about which branch is used for larger steps. -/
theorem trapped (g H next : ℝ → ℝ)
    (full : ∀ u, |g u / H u| ≤ 1/4 → next u = u - g u / H u)
    (high : ∀ u ∈ Set.Icc (-1/1000 : ℝ) (5/1000),
      16/100 < g u ∧ |g u / H u| < 1/4 ∧
      u - g u / H u ∈ Set.Icc (-185/1000 : ℝ) (-183/1000))
    (low : ∀ u ∈ Set.Icc (-185/1000 : ℝ) (-183/1000),
      g u < -16/100 ∧ |g u / H u| < 1/4 ∧
      u - g u / H u ∈ Set.Icc (-1/1000 : ℝ) (5/1000)) (n : ℕ) :
    16/100 < |g (next^[n] 0)| := by
  have mem (m : ℕ) : next^[m] 0 ∈ Set.Icc (-1/1000 : ℝ) (5/1000) ∨
      next^[m] 0 ∈ Set.Icc (-185/1000 : ℝ) (-183/1000) := by
    induction m with
    | zero => left; norm_num [Set.mem_Icc]
    | succ m ih =>
      rw [Function.iterate_succ_apply']
      rcases ih with h | h
      · right
        rw [full _ (high _ h).2.1.le]
        exact (high _ h).2.2
      · left
        rw [full _ (low _ h).2.1.le]
        exact (low _ h).2.2
  rcases mem n with h | h
  · exact (high _ h).1.trans_le (le_abs_self _)
  · exact lt_of_lt_of_le (by linarith only [(low _ h).1]) (neg_le_abs _)

end
end CellsProofs.Chemistry.BindingArmijo

import CellsProofs.Chemistry.BindingFeasibility

/-! # Changing the reference form in rapid binding

All concentrations are in mM. Each binder uses one fixed shift per ligand
across its present forms. Different ligand minima may occur in different
forms. No single form needs to realize the whole shift. The objective uses
held rows, with any fixed activities already included in the log weights.
The equalities are over the reals. -/

namespace CellsProofs.Chemistry.BindingReference

open BindingEnsemble BindingResponse BindingEquilibrium BindingFeasibility
open scoped BigOperators

noncomputable section

variable {I : Type*} [Fintype I]

/-- Isolate one term exactly before evaluating log(1 + tail). Choosing a
maximizer keeps every exponential in the tail at most one, even at ties. -/
theorem log_partition_anchor [DecidableEq I] (a : I → ℝ) (k : I) :
    Real.log (∑ i, Real.exp (a i)) =
      a k + Real.log (1 + ∑ i ∈ Finset.univ.erase k, Real.exp (a i - a k)) := by
  have h : ∑ i, Real.exp (a i - a k) =
      1 + ∑ i ∈ Finset.univ.erase k, Real.exp (a i - a k) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    simp only [sub_self, Real.exp_zero]
  have hp : 0 < ∑ i, Real.exp (a i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨k, Finset.mem_univ k⟩
  rw [← h]
  simp only [Real.exp_sub, ← Finset.sum_div, Real.log_div hp.ne' (Real.exp_ne_zero _),
    Real.log_exp]
  ring

/-- Even the smallest positive second weight changes the real objective. -/
theorem positive_tail (a : ℝ) : 0 < Real.log (1 + Real.exp a) :=
  Real.log_pos (lt_add_of_pos_right _ (Real.exp_pos a))

variable [Nonempty I]

/-- The normalized expectation follows the count shift, independently of
the common log offset. -/
theorem mean_shift (a g : I → ℝ) (s c : ℝ) :
    mean (fun i => a i - s) (fun i => g i - c) = mean a g - c := by
  have hp : 0 < ∑ i, Real.exp (a i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  have hn : ∑ i, fraction a i = 1 := by simp [fraction, ← Finset.sum_div, hp.ne']
  simp only [mean, fraction_shift, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
    hn, one_mul]

/-- A dominant form can be used as the origin for the second moments.
Each column can have its own center. -/
theorem covariance_shift (a g h : I → ℝ) (s c d : ℝ) :
    mean (fun i => a i - s) (fun i => (g i - c) * (h i - d)) -
      mean (fun i => a i - s) (fun i => g i - c) *
        mean (fun i => a i - s) (fun i => h i - d) =
      mean a (fun i => g i * h i) - mean a g * mean a h := by
  rw [covariance_eq_centered (fun i => a i - s) (fun i => g i - c) (fun i => h i - d),
      covariance_eq_centered a g h]
  simp only [fraction_shift, mean_shift, sub_sub_sub_cancel_right]

variable {L B : Type*} [Fintype L] [Fintype B] {F : B → Type*} [∀ b, Fintype (F b)]

/-- Subtract the same integer in every form of a given binder and row. -/
def relativeCounts (n : (b : B) → F b → L → ℤ) (k : B → L → ℤ) (b : B) (i : F b) (j : L) :=
  n b i j - k b j

/-- Shift the free-plus-bound total by the corresponding amount, once per binder. -/
def room (T : B → ℝ) (k : B → L → ℤ) (t : L → ℝ) (j : L) : ℝ :=
  t j - ∑ b, T b * (k b j : ℝ)

/-- An optional constant log-weight shift allows a new base to have log weight zero. -/
def relativeBeta (a : (b : B) → F b → ℝ) (c : B → ℝ) (b : B) (i : F b) := a b i - c b

variable (T : B → ℝ) (a : (b : B) → F b → ℝ) (n : (b : B) → F b → L → ℤ)
  (k : B → L → ℤ) (c : B → ℝ) (t u : L → ℝ)

omit [Fintype B] [∀ b, Fintype (F b)] in
theorem relative_weight (b : B) (i : F b) :
    logWeight (relativeBeta a c b i) (relativeCounts n k b i) u =
      logWeight (a b i) (n b i) u - logWeight (c b) (k b) u := by
  simp only [logWeight, relativeBeta, relativeCounts, Int.cast_sub, sub_mul,
    Finset.sum_sub_distrib]
  ring

omit [Fintype B] in
theorem same_fraction (b : B) (i : F b) :
    fraction (fun r => logWeight (relativeBeta a c b r) (relativeCounts n k b r) u) i =
      fraction (fun r => logWeight (a b r) (n b r) u) i := by
  simp_rw [relative_weight]
  exact fraction_shift _ _ _

variable [∀ b, Nonempty (F b)]

/-- This is the numerator of the residual test. A relative tolerance based
on the magnitudes of individual terms can change under the same shift. -/
theorem same_residual (j : L) :
    total T (relativeBeta a c) (relativeCounts n k) u j - room T k t j =
      total T a n u j - t j := by
  have h (b : B) :
      mean (fun i => logWeight (relativeBeta a c b i) (relativeCounts n k b i) u)
        (fun i => (relativeCounts n k b i j : ℝ)) =
      mean (fun i => logWeight (a b i) (n b i) u) (fun i => (n b i j : ℝ)) - k b j := by
    simp only [relative_weight, relativeCounts, Int.cast_sub]
    exact mean_shift _ _ _ _
  simp only [total, h, mul_sub, Finset.sum_sub_distrib, room]
  ring

/-- The same free concentrations solve either set of balance equations. -/
theorem same_equilibrium :
    (∀ j, total T (relativeBeta a c) (relativeCounts n k) u j = room T k t j) ↔
      ∀ j, total T a n u j = t j := by
  apply forall_congr'
  intro j
  rw [← sub_eq_zero, same_residual, sub_eq_zero]

/-- The free diagonal and every entry of the binder covariance sum agree. -/
theorem same_response [DecidableEq L] (x : L → ℝ) :
    response x T
      (fun b i => logWeight (relativeBeta a c b i) (relativeCounts n k b i) u)
      (fun b i j => (relativeCounts n k b i j : ℝ)) =
    response x T (fun b i => logWeight (a b i) (n b i) u)
      (fun b i j => (n b i j : ℝ)) := by
  unfold response
  congr 1
  refine Finset.sum_congr rfl fun b _ => ?_
  ext j l
  simp only [binderResponse, relative_weight, relativeCounts, Int.cast_sub]
  exact congrArg (T b * ·) (covariance_shift _ _ _ _ _ _)

private theorem swap_terms (v : L → ℝ) :
    ∑ j, (∑ b, T b * (k b j : ℝ)) * v j =
      ∑ b, T b * ∑ j, (k b j : ℝ) * v j := by
  simp only [Finset.mul_sum, Finset.sum_mul, mul_assoc]
  exact Finset.sum_comm

private theorem log_partition_sub (g : I → ℝ) (s : ℝ) :
    Real.log (∑ i, Real.exp (g i - s)) = Real.log (∑ i, Real.exp (g i)) - s := by
  have hp : 0 < ∑ i, Real.exp (g i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  simp only [Real.exp_sub, ← Finset.sum_div, Real.log_div hp.ne' (Real.exp_ne_zero _),
    Real.log_exp]

/-- Count shifts cancel identically. Resetting the standard log weight
adds a constant independent of the free concentrations. -/
theorem potential_shift :
    potential T (relativeBeta a c) (relativeCounts n k) (room T k t) u =
      potential T a n t u - ∑ b, T b * c b := by
  simp only [potential, relative_weight]
  have h (b : B) := log_partition_sub (fun i => logWeight (a b i) (n b i) u)
      (logWeight (c b) (k b) u)
  simp only [h, room, sub_mul, Finset.sum_sub_distrib, swap_terms, mul_sub]
  simp only [logWeight, mul_add, Finset.sum_add_distrib]
  ring

/-- Armijo compares a change in the same objective at fixed totals. The
signed required change already includes the step length and slope. -/
theorem same_armijo (v : L → ℝ) (change : ℝ) :
    (potential T (relativeBeta a c) (relativeCounts n k) (room T k t) v ≤
      potential T (relativeBeta a c) (relativeCounts n k) (room T k t) u + change) ↔
    potential T a n t v ≤ potential T a n t u + change := by
  rw [potential_shift, potential_shift, sub_add_eq_add_sub, sub_le_sub_iff_right]

omit [Fintype B] in
/-- A directional floor is translated by the projection of the shift.
This calculation still works when the minimizing form changes with direction. -/
theorem translated_floor (b : B) (d : L → ℝ) :
    formFloor (relativeCounts n k b) d =
      formFloor (n b) d - ∑ j, (k b j : ℝ) * d j := by
  let q (i : F b) := ∑ j, (n b i j : ℝ) * d j
  let s := ∑ j, (k b j : ℝ) * d j
  change (Finset.univ.inf' Finset.univ_nonempty
    (fun i => ∑ j, (↑(n b i j - k b j) : ℝ) * d j)) =
      Finset.univ.inf' Finset.univ_nonempty q - s
  simp only [Int.cast_sub, sub_mul, Finset.sum_sub_distrib]
  change Finset.univ.inf' Finset.univ_nonempty (fun i => q i - s) = _
  obtain ⟨i, hi, eq⟩ := Finset.univ.exists_mem_eq_inf' Finset.univ_nonempty q
  apply le_antisymm
  · rw [eq]
    exact Finset.inf'_le _ hi
  · exact Finset.le_inf' _ _ fun j hj => sub_le_sub_right (Finset.inf'_le q hj) s

/-- Every simplex test agrees, including equality at the strict feasibility boundary. -/
theorem same_margin (d : L → ℝ) :
    margin T (relativeCounts n k) (room T k t) d = margin T n t d := by
  simp only [margin, translated_floor, room, sub_mul, mul_sub,
    Finset.sum_sub_distrib, swap_terms]
  ring

end

end CellsProofs.Chemistry.BindingReference

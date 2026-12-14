import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.SplitIfs

/-! # Grounded capacitor refresh

Patch capacitances are in F, charge in C and potentials in V. A masked patch
has zero capacitance. A fixed node has zero *correction* to its boundary value.
The scale uses the full matrix, including the nodes removed by grounding.
-/

namespace CellsProofs.Tissue.GroundedCapacitor

open Matrix
open scoped Matrix

noncomputable section

variable {N P : Type*} [DecidableEq N]

def incidence (a b i : N) : ℝ :=
  (if i = a then 1 else 0) - (if i = b then 1 else 0)

section Patches

variable [Fintype P] (inside outside : P → N) (c : P → ℝ)

/-- Each active patch contributes a rank-one matrix, including parallel patches. -/
def capacitor : Matrix N N ℝ := Matrix.of fun i j =>
  ∑ p, c p * incidence (inside p) (outside p) i * incidence (inside p) (outside p) j

theorem entry_bound (hc : ∀ p, 0 ≤ c p) (i j : N) :
    |capacitor inside outside c i j| ≤ capacitor inside outside c i i := by
  simp only [capacitor, of_apply]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro p _
  unfold incidence
  split_ifs <;> simp [abs_of_nonneg (hc p), hc p]

/-- The dense and diagonal paths choose the same scale before masking. -/
theorem scale_eq [Fintype N] [Nonempty N] (hc : ∀ p, 0 ≤ c p) :
    Finset.univ.sup' Finset.univ_nonempty
      (fun ij : N × N => |capacitor inside outside c ij.1 ij.2|) =
    Finset.univ.sup' Finset.univ_nonempty (fun i => capacitor inside outside c i i) := by
  apply le_antisymm
  · refine Finset.sup'_le _ _ fun ij _ => ?_
    exact Finset.le_sup'_of_le _ (Finset.mem_univ ij.1) (entry_bound inside outside c hc _ _)
  · refine Finset.sup'_le _ _ fun i _ => ?_
    exact Finset.le_sup'_of_le _ (Finset.mem_univ (i, i)) (le_abs_self _)

variable (fixed : N → Prop)

/-- Every patch touches a held outside node. Two distinct free cells cannot
share an off-diagonal entry even if they share that held node. -/
theorem free_offdiag (held : ∀ p, fixed (outside p)) {i j : N}
    (hi : ¬ fixed i) (hj : ¬ fixed j) (hne : i ≠ j) :
    capacitor inside outside c i j = 0 := by
  refine Finset.sum_eq_zero fun p _ => ?_
  have left : i ≠ outside p := fun e => hi (e.symm ▸ held p)
  have right : j ≠ outside p := fun e => hj (e.symm ▸ held p)
  by_cases h : i = inside p
  · have other : j ≠ inside p := fun e => hne (h.trans e.symm)
    simp [incidence, right, other]
  · simp [incidence, h, left]

theorem free_positive (hc : ∀ p, 0 ≤ c p) (held : ∀ p, fixed (outside p))
    {i : N} (hi : ¬ fixed i) (covered : ∃ p, inside p = i ∧ 0 < c p) :
    0 < capacitor inside outside c i i := by
  obtain ⟨p, rfl, hp⟩ := covered
  have h : inside p ≠ outside p := fun e => hi (e.symm ▸ held p)
  refine Finset.sum_pos' (fun k _ => ?_) ⟨p, Finset.mem_univ _, ?_⟩
  · rw [mul_assoc]
    exact mul_nonneg (hc k) (mul_self_nonneg _)
  · simpa [incidence, h] using hp

end Patches

variable (K : Matrix N N ℝ) (fixed : N → Prop) [DecidablePred fixed] (s : ℝ)

/-- Keep the scaled free block and put identity rows on the fixed coordinates. -/
def reduced : Matrix N N ℝ := Matrix.of fun i j =>
  if fixed i ∨ fixed j then (if i = j then 1 else 0) else K i j / s

def weight (i : N) : ℝ := if fixed i then 1 else K i i / s

def factor : Matrix N N ℝ := diagonal fun i => Real.sqrt (weight K fixed s i)

theorem reduced_eq
    (off : ∀ i j, ¬ fixed i → ¬ fixed j → i ≠ j → K i j = 0) :
    reduced K fixed s = diagonal (weight K fixed s) := by
  ext i j
  by_cases h : i = j
  · subst j
    simp [reduced, weight]
  · rw [diagonal_apply_ne _ h]
    by_cases a : fixed i
    · simp [reduced, h, a]
    by_cases b : fixed j
    · simp [reduced, h, b]
    simp [reduced, a, b, off i j a b h]

omit [DecidableEq N] in
theorem weight_pos (hs : 0 < s) (pos : ∀ i, ¬ fixed i → 0 < K i i) (i : N) :
    0 < weight K fixed s i := by
  unfold weight
  split
  · exact one_pos
  · exact div_pos (pos i ‹_›) hs

variable [Fintype N]

theorem factor_correct (hs : 0 < s) (pos : ∀ i, ¬ fixed i → 0 < K i i)
    (hd : reduced K fixed s = diagonal (weight K fixed s)) :
    (reduced K fixed s).PosDef ∧
    factor K fixed s * (factor K fixed s)ᵀ = reduced K fixed s ∧
    ∀ i, 0 < factor K fixed s i i := by
  have hw := weight_pos K fixed s hs pos
  rw [hd]
  refine ⟨PosDef.diagonal hw, ?_, ?_⟩
  · unfold factor
    rw [diagonal_transpose, diagonal_mul_diagonal]
    exact congrArg diagonal (funext fun i => Real.mul_self_sqrt (hw i).le)
  · intro i
    rw [factor, diagonal_apply_eq]
    exact Real.sqrt_pos.mpr (hw i)

def rhs (q b : N → ℝ) (i : N) : ℝ :=
  if fixed i then 0 else (q i - (K *ᵥ b) i) / s

/-- Masking implements the original free-node charge equations and the held
potentials. This direction also applies to the coupled dense path. -/
theorem pinned_iff (hs : 0 < s) (q b x : N → ℝ) :
    reduced K fixed s *ᵥ x = rhs K fixed s q b ↔
      (∀ i, fixed i → x i = 0) ∧ (∀ i, ¬ fixed i → (K *ᵥ (x + b)) i = q i) := by
  have fixedRow (i : N) (hi : fixed i) :
      (reduced K fixed s *ᵥ x) i = x i := by
    simp [mulVec, dotProduct, reduced, hi]
  have freeRow (zero : ∀ j, fixed j → x j = 0) (i : N) (hi : ¬ fixed i) :
      (reduced K fixed s *ᵥ x) i = rhs K fixed s q b i ↔ (K *ᵥ (x + b)) i = q i := by
    have row : (reduced K fixed s *ᵥ x) i = (K *ᵥ x) i / s := by
      simp only [mulVec, dotProduct, Finset.sum_div]
      apply Finset.sum_congr rfl
      intro j _
      by_cases hj : fixed j
      · simp [zero j hj]
      · simp [reduced, hi, hj, div_mul_eq_mul_div]
    rw [row, rhs, if_neg hi, div_left_inj' hs.ne', mulVec_add, Pi.add_apply,
      eq_sub_iff_add_eq]
  constructor
  · intro e
    have zero (i : N) (hi : fixed i) : x i = 0 := by
      rw [← fixedRow i hi, e, rhs, if_pos hi]
    exact ⟨zero, fun i hi => (freeRow zero i hi).mp (congrFun e i)⟩
  · rintro ⟨zero, free⟩
    funext i
    by_cases hi : fixed i
    · rw [fixedRow i hi, zero i hi, rhs, if_pos hi]
    · exact (freeRow zero i hi).mpr (free i hi)

/-- The unique correction to the prescribed boundary vector in the diagonal case. -/
theorem solve_iff (hs : 0 < s) (pos : ∀ i, ¬ fixed i → 0 < K i i)
    (hd : reduced K fixed s = diagonal (weight K fixed s)) (q b x : N → ℝ) :
    ((∀ i, fixed i → x i = 0) ∧ (∀ i, ¬ fixed i → (K *ᵥ (x + b)) i = q i)) ↔
    x = fun i => if fixed i then 0 else (q i - (K *ᵥ b) i) / K i i := by
  rw [← pinned_iff K fixed s hs, hd, funext_iff, funext_iff]
  apply forall_congr'
  intro i
  rw [mulVec_diagonal]
  by_cases hi : fixed i
  · simp [weight, rhs, hi]
  simp only [weight, rhs, if_neg hi, div_mul_eq_mul_div, div_left_inj' hs.ne',
    eq_div_iff (pos i hi).ne', mul_comm (K i i)]

/-- From the active patches alone, one diagonal factor and a unique solution
to the full held-voltage problem, with the dense routine's normalization. -/
theorem grounded_refresh [Fintype P] [Nonempty N] (inside outside : P → N) (c : P → ℝ)
    (hc : ∀ p, 0 ≤ c p) (held : ∀ p, fixed (outside p))
    (live : ∃ i, ¬ fixed i)
    (covered : ∀ i, ¬ fixed i → ∃ p, inside p = i ∧ 0 < c p) (q b : N → ℝ) :
    let M := capacitor inside outside c
    let scale := Finset.univ.sup' Finset.univ_nonempty (fun ij : N × N => |M ij.1 ij.2|)
    0 < scale ∧
    factor M fixed scale * (factor M fixed scale)ᵀ = reduced M fixed scale ∧
    ∃! x : N → ℝ, (∀ i, fixed i → x i = 0) ∧ (∀ i, ¬ fixed i → (M *ᵥ (x + b)) i = q i) := by
  dsimp only
  rw [scale_eq inside outside c hc]
  let M := capacitor inside outside c
  let scale := Finset.univ.sup' Finset.univ_nonempty (fun i => M i i)
  have pos (i : N) (hi : ¬ fixed i) : 0 < M i i :=
    free_positive inside outside c fixed hc held hi (covered i hi)
  obtain ⟨i, hi⟩ := live
  have hs : 0 < scale :=
    (pos i hi).trans_le (Finset.le_sup' (fun j => M j j) (Finset.mem_univ i))
  have hd := reduced_eq M fixed scale fun _ _ => free_offdiag inside outside c fixed held
  refine ⟨hs, (factor_correct M fixed scale hs pos hd).2.1, ?_⟩
  have eqn := solve_iff M fixed scale hs pos hd q b
  exact ⟨_, (eqn _).mpr rfl, fun x hx => (eqn x).mp hx⟩

end
end CellsProofs.Tissue.GroundedCapacitor

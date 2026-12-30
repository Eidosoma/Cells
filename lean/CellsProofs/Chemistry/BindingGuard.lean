import CellsProofs.Chemistry.BindingArmijo

/-! # Certifying a rounded binding trial

The solver proposes a displacement and stores new log concentrations.
The displacement of the stored point can differ from the proposal. Test
the form range and response on the displacement that actually occurred.
The other route below compares two partition sums without subtracting
rounded objective values. Neither result assumes exact Newton arithmetic. -/

namespace CellsProofs.Chemistry.BindingGuard

open BindingArmijo BindingEquilibrium BindingFeasibility
open scoped Matrix

noncomputable section

section Range

variable {I F : Type*} [Fintype I] [Fintype F] [Nonempty F]

/-- One maximum and one minimum over the present forms of a single binder.
The argument is a change of ligand log concentrations. -/
def spread (n : F → I → ℤ) (w : I → ℝ) : ℝ :=
  let p := fun f => speed (n f) w
  Finset.univ.sup' Finset.univ_nonempty p - Finset.univ.inf' Finset.univ_nonempty p

/-- Testing the two extrema is equivalent to testing every pair. -/
theorem spread_le (n : F → I → ℤ) (w : I → ℝ) (r : ℝ) :
    spread n w ≤ r ↔ ∀ f g, |speed (n f) w - speed (n g) w| ≤ r := by
  let p := fun f => speed (n f) w
  obtain ⟨i, _, hi⟩ := Finset.univ.exists_mem_eq_sup' Finset.univ_nonempty p
  obtain ⟨j, _, hj⟩ := Finset.univ.exists_mem_eq_inf' Finset.univ_nonempty p
  change Finset.univ.sup' Finset.univ_nonempty p - Finset.univ.inf' Finset.univ_nonempty p ≤ r ↔
    ∀ f g, |p f - p g| ≤ r
  constructor
  · intro h f g
    have upper (k : F) := Finset.le_sup' p (Finset.mem_univ k)
    have lower (k : F) := Finset.inf'_le p (Finset.mem_univ k)
    exact abs_sub_le_iff.mpr
      ⟨(sub_le_sub (upper f) (lower g)).trans h, (sub_le_sub (upper g) (lower f)).trans h⟩
  · intro h
    rw [hi, hj]
    exact (le_abs_self _).trans (h i j)

/-- A different reference form translates all projected counts together.
The decision is unchanged even for signed counts and mixed directions. -/
theorem rebase (n : F → I → ℤ) (w : I → ℝ) (base : I → ℤ) :
    spread (fun f => n f - base) w = spread n w := by
  apply le_antisymm
  · rw [spread_le]
    intro f g
    simpa [speed, dotProduct, sub_mul, Finset.sum_sub_distrib] using
      (spread_le n w _).mp le_rfl f g
  · rw [spread_le]
    intro f g
    have h := (spread_le (fun f => n f - base) w _).mp le_rfl f g
    simp only [speed, dotProduct, Pi.sub_apply, Int.cast_sub, sub_mul, Finset.sum_sub_distrib,
      sub_sub_sub_cancel_right] at h
    exact h

/-- In the 65-form fixture the sufficient range limit is sixteen
times smaller than the solver's quarter-unit ligand cutoff. -/
theorem ladder_range (w : ℝ) :
    spread (fun f : Fin 65 => fun _ : Unit => (f.val : ℤ)) (fun _ => w) ≤ 1 ↔
      |w| ≤ 1/64 := by
  rw [spread_le]
  constructor
  · intro h
    have bound := h 64 0
    norm_num [speed, dotProduct, abs_mul, show (64 : Fin 65).val = 64 from rfl] at bound
    linarith only [bound]
  · intro h f g
    have bound (i : Fin 65) : (i.val : ℝ) ≤ 64 := by
      exact_mod_cast Nat.le_of_lt_succ i.isLt
    simp only [speed, dotProduct, Fintype.sum_unique, Int.cast_natCast, ← sub_mul, abs_mul]
    have diff : |(f.val : ℝ) - g.val| ≤ 64 := abs_sub_le_iff.mpr
      ⟨(sub_le_self _ (by positivity)).trans (bound f),
       (sub_le_self _ (by positivity)).trans (bound g)⟩
    linarith only [mul_le_mul diff h (abs_nonneg w) (by norm_num)]

end Range

/-- Let s be the nominal directional derivative times the trial length.
Even if rounding leaves only half the predicted descent, the actual
displacement wins at least 1/32 of the prediction under these tests.
All inner products use the real response at the start of the step. -/
theorem stored_step {I B : Type*} [Fintype I] [DecidableEq I] [Fintype B]
    {F : B → Type*} [∀ b, Fintype (F b)] [∀ b, Nonempty (F b)]
    (T : B → ℝ) (hT : ∀ b, 0 ≤ T b) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → I → ℤ) (t u v : I → ℝ) (s : ℝ)
    (down : s < 0) (small : ∀ i, |(v - u) i| ≤ 1)
    (span : ∀ b, spread (n b) (v - u) ≤ 1)
    (retain : dotProduct (total T a n u - t) (v - u) ≤ s/2)
    (solve : dotProduct (v - u) (curvature T a n u *ᵥ (v - u)) ≤
      -5/4 * dotProduct (total T a n u - t) (v - u)) :
    potential T a n t v - potential T a n t u ≤ s/32 ∧
    potential T a n t v < potential T a n t u + s/10000 := by
  have inc := increment T hT a n t u (v - u) 1 (by simpa only [one_mul] using small)
    (fun b => by simpa only [one_mul] using (spread_le _ _ _).mp (span b))
  have eq : (fun i => u i + 1 * (v - u) i) = v := by
    funext i
    simp
  rw [eq] at inc
  constructor <;> linarith only [inc, solve, retain, down]

/-- Scalar independent test at unit total ligand. For a positive binder
concentration B and partition sums z₀,z₁, a comparison between an exact
ratio and an exponential resolves the required change r in mM. It works
even when both rounded values of the potential are the same. -/
theorem partition_test {B z₀ z₁ : ℝ} (hB : 0 < B) (h₀ : 0 < z₀) (h₁ : 0 < z₁)
    (u v r : ℝ) :
    (Real.exp v - v + B * Real.log z₁) - (Real.exp u - u + B * Real.log z₀) ≤ r ↔
      z₁ / z₀ ≤ Real.exp ((r + (v - u) - (Real.exp v - Real.exp u)) / B) := by
  rw [← Real.log_le_iff_le_exp (div_pos h₁ h₀), Real.log_div h₁.ne' h₀.ne', le_div_iff₀ hB]
  constructor <;> intro h <;> linarith only [h]

end
end CellsProofs.Chemistry.BindingGuard

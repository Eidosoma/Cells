import CellsProofs.Chemistry.BindingMultiplicity

/-! # The direction used for the free and bound parts of a balance

For one 1 mM binder with mutually exclusive releases, let v be a
nonnegative direction. The free term uses v. For the bound term, the
exact product kᵢ vᵢ and the supplied coefficient hᵢ may differ. Even a
tiny difference can consume the projected inventory near a boundary.

This is a statement over the reals, conditional on the displayed
inequalities. Binary64 operation order and solver acceptance are
separate numerical questions. -/

namespace CellsProofs.Chemistry.BindingProjection

open BindingMultiplicity
noncomputable section

variable {L : Type*} [Fintype L]
variable {k : L → ℕ} {t v h p y x : L → ℝ} {H m b c τ ε : ℝ}

/-- Margin when the minimum count supplied to the projection is −H. -/
def margin (v t : L → ℝ) (H : ℝ) : ℝ := H + ∑ i, v i * t i

/-- Weighted stock on the right of the balance, including the base c. -/
def stock (v h y p : L → ℝ) (H c : ℝ) : ℝ :=
  (∑ i, v i * y i) + H * c + ∑ i, (H - h i) * p i

/-- At the boundary, even exact arithmetic on the stored direction reports a
strictly positive margin if any product falls short of the largest. -/
theorem boundary (r : L → ℝ) (hr : ∀ i, 0 < r i) (one : ∑ i, r i = 1)
    (high : ∀ i, v i * k i ≤ H) :
    0 < margin v (fun i => -(k i : ℝ) * r i) H ↔ ∃ i, v i * k i < H := by
  have exact_sum : margin v (fun i => -(k i : ℝ) * r i) H =
      ∑ i, (H - v i * k i) * r i := by
    unfold margin
    calc
      _ = H * (∑ i, r i) + ∑ i, v i * (-(k i : ℝ) * r i) := by rw [one, mul_one]
      _ = _ := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
  rw [exact_sum]
  have nonneg : ∀ i ∈ Finset.univ, 0 ≤ (H - v i * k i) * r i :=
    fun i _ => mul_nonneg (sub_nonneg.mpr (high i)) (hr i).le
  rw [lt_iff_le_and_ne, and_iff_right (Finset.sum_nonneg nonneg), ne_comm,
    Ne, Finset.sum_eq_zero_iff_of_nonneg nonneg]
  constructor
  · intro hn
    by_contra! h
    exact hn fun i _ => by rw [le_antisymm (high i) (h i), sub_self, zero_mul]
  · rintro ⟨i, hi⟩ hall
    exact (mul_pos (sub_pos.mpr hi) (hr i)).ne' (hall i (Finset.mem_univ _))

omit [Fintype L] in
/-- A component residual no larger than τ after dividing by the release
count gives a lower bound on the concentration of each occupied form. -/
theorem form_floor (hk : ∀ i, 0 < (k i : ℝ)) (hy : ∀ i, 0 ≤ y i)
    (res : ∀ i, |y i - k i * p i - t i| ≤ τ * k i) (i : L) :
    -t i / k i - τ ≤ p i := by
  rw [sub_le_iff_le_add, div_le_iff₀ (hk i)]
  linarith [(abs_le.mp (res i)).2, hy i]

/-- The error in the projected stock is exactly the sum of product errors
weighted by form concentrations, when the weights and totals are fixed. -/
theorem product_error :
    stock v h y p H c - stock v (fun i => v i * k i) y p H c =
      ∑ i, (v i * k i - h i) * p i := by
  unfold stock
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Only the upper half of the projected test is needed. If the slack
alone uses most of the margin, the free inventory must be small. -/
theorem projected_cap (hk : ∀ i, 0 < (k i : ℝ)) (hy : ∀ i, 0 ≤ y i)
    (hc : 0 ≤ c) (hh : 0 ≤ H) (high : ∀ i, h i ≤ H) (low : ∀ i, m ≤ v i * k i)
    (res : ∀ i, |y i - k i * p i - t i| ≤ τ * k i)
    (bound : stock v h y p H c ≤ (1 + τ) * margin v t H) :
    m * pool k y + ∑ i, (H - h i) * (-t i / k i - τ) ≤ (1 + τ) * margin v t H := by
  have free : m * pool k y ≤ ∑ i, v i * y i := by
    rw [pool, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    calc
      _ ≤ v i * k i * (y i / k i) :=
        mul_le_mul_of_nonneg_right (low i) (div_nonneg (hy i) (hk i).le)
      _ = _ := by
        field_simp [(hk i).ne']
        ring
  apply le_trans _ bound
  exact add_le_add (free.trans (le_add_of_nonneg_right (mul_nonneg hh hc)))
    (Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (form_floor hk hy res i) (sub_nonneg.mpr (high i)))

/-- Compare the cap with the lower bound required for accurate components.
The concentration tolerance ε is independent of the test allowance τ. -/
theorem incompatible (root : Balance k t x b) {B : ℝ} (hb : b ≤ B)
    (he : ε ∈ Set.Icc (0 : ℝ) 1) (hm : 0 ≤ m)
    (hy : ∀ i, 0 ≤ y i) (hc : 0 ≤ c) (hh : 0 ≤ H)
    (high : ∀ i, h i ≤ H) (low : ∀ i, m ≤ v i * k i)
    (res : ∀ i, |y i - k i * p i - t i| ≤ τ * k i)
    (bound : stock v h y p H c ≤ (1 + τ) * margin v t H)
    (gap : (1 + τ) * margin v t H <
      m * ((1 - ε) * (1 + pool k t - B)) + ∑ i, (H - h i) * (-t i / k i - τ)) :
    ¬ ∀ i, |y i - x i| ≤ ε * x i := by
  intro trial
  have needed := (necessary root hb he trial).1
  have cap := projected_cap root.mult hy hc hh high low res bound
  exact (not_le.mpr gap) ((add_le_add (mul_le_mul_of_nonneg_left needed hm) le_rfl).trans cap)


/-- The stored direction scaled by 2^54, with its three products rounded
to binary64 and scaled the same way. The two relaxed balances force
a component error greater than 5.7% on the higher neighbor. -/
theorem forces_error_257 {x y p : Fin 3 → ℝ}
    (root : Balance ![7, 10, 11] ![-7/4, -10/4, -11/2 + 1/2^50] x b)
    (hy : ∀ i, 0 ≤ y i) (hc : 0 ≤ c)
    (res : ∀ i : Fin 3, |y i - (![7, 10, 11] i : ℝ) * p i - ![-7/4, -10/4, -11/2 + 1/2^50] i| ≤
      (1 / 10^9 : ℝ) * ![7, 10, 11] i)
    (bound : stock ![7710442941801627, 5397310059261139, 4906645508419217]
      ![53973100592611392, 53973100592611392, 53973100592611384] y p 53973100592611392 c ≤
      (1 + 1 / 10^9) * margin ![7710442941801627, 5397310059261139, 4906645508419217]
        ![-7/4, -10/4, -11/2 + 1/2^50] 53973100592611392) :
    ¬ ∀ i, |y i - x i| ≤ (57 / 1000) * x i := by
  refine incompatible (m := 53973100592611387) (τ := 1 / 10^9) root (base_cap root 2)
    (by norm_num [Set.mem_Icc]) (by norm_num) hy hc (by norm_num) ?_ ?_ ?_ bound ?_
  · intro i
    fin_cases i <;> norm_num
  · intro i
    fin_cases i <;> norm_num
  · intro i
    have hr := res i
    fin_cases i <;> norm_num at hr ⊢ <;> exact hr
  · norm_num [margin, pool, Fin.sum_univ_three, Matrix.cons_val_two]

/-- The stored direction scaled by 2^55, with its three products rounded
to binary64 and scaled the same way. The two relaxed balances force
a component error greater than 40% on the higher neighbor. -/
theorem forces_error_271 {x y p : Fin 3 → ℝ}
    (root : Balance ![7, 9, 13] ![-7/4, -9/4, -13/2 + 1/2^50] x b)
    (hy : ∀ i, 0 ≤ y i) (hc : 0 ≤ c)
    (res : ∀ i : Fin 3, |y i - (![7, 9, 13] i : ℝ) * p i - ![-7/4, -9/4, -13/2 + 1/2^50] i| ≤
      (1 / 10^9 : ℝ) * ![7, 9, 13] i)
    (bound : stock ![15554868085678170, 12098230733305244, 8375698199980553]
      ![108884076599747184, 108884076599747200, 108884076599747184] y p 108884076599747200 c ≤
      (1 + 1 / 10^9) * margin ![15554868085678170, 12098230733305244, 8375698199980553]
        ![-7/4, -9/4, -13/2 + 1/2^50] 108884076599747200) :
    ¬ ∀ i, |y i - x i| ≤ (2 / 5) * x i := by
  refine incompatible (m := 108884076599747189) (τ := 1 / 10^9) root (base_cap root 2)
    (by norm_num [Set.mem_Icc]) (by norm_num) hy hc (by norm_num) ?_ ?_ ?_ bound ?_
  · intro i
    fin_cases i <;> norm_num
  · intro i
    fin_cases i <;> norm_num
  · intro i
    have hr := res i
    fin_cases i <;> norm_num at hr ⊢ <;> exact hr
  · norm_num [margin, pool, Fin.sum_univ_three, Matrix.cons_val_two]

end
end CellsProofs.Chemistry.BindingProjection

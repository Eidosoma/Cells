import CellsProofs.Chemistry.BindingReference

/-! # Strict binding margins before vertex normalization

The sign can be tested on a positive multiple of a vertex. For a binder
whose forms can release at most one of several ligands, the negative
parts of the signed ligand inventories compete for the same binder pool.
All amounts per volume are in mM. -/

namespace CellsProofs.Chemistry.BindingDirections

open BindingFeasibility BindingEquilibrium
noncomputable section

variable {L B : Type*} [Fintype L] [Fintype B]
  {F : B → Type*} [∀ b, Fintype (F b)] [∀ b, Nonempty (F b)]

private theorem scale_floor {I : Type*} [Fintype I] [Nonempty I]
    (n : I → L → ℤ) (d : L → ℝ) {k : ℝ} (hk : 0 ≤ k) :
    formFloor n (fun j => k * d j) = k * formFloor n d := by
  let p := fun i => ∑ j, (n i j : ℝ) * d j
  change (Finset.univ.inf' Finset.univ_nonempty
    (fun i => ∑ j, (n i j : ℝ) * (k * d j))) = k * Finset.univ.inf' Finset.univ_nonempty p
  have h := Finset.comp_inf'_eq_inf'_comp (f := p) Finset.univ_nonempty
      (fun x => k * x) (fun x y => mul_min_of_nonneg x y hk)
  refine Eq.trans ?_ h.symm
  simp only [Function.comp_def, p, Finset.mul_sum, mul_left_comm]

theorem scale_margin (T : B → ℝ) (n : (b : B) → F b → L → ℤ) (t d : L → ℝ)
    {k : ℝ} (hk : 0 ≤ k) :
    margin T n t (fun j => k * d j) = k * margin T n t d := by
  simp only [margin, scale_floor _ _ hk, mul_sub, Finset.mul_sum, mul_left_comm]

/-- A common positive denominator can be left out of a strict sign test.
The conclusion also holds when the unnormalized margin is exactly zero. -/
theorem integer_direction (T : B → ℝ) (n : (b : B) → F b → L → ℤ)
    (t : L → ℝ) (v : L → ℕ) {den : ℕ} (hd : 0 < den) :
    0 < margin T n t (fun j => (v j : ℝ) / den) ↔
      0 < margin T n t (fun j => (v j : ℝ)) := by
  have h : (0 : ℝ) < den := by exact_mod_cast hd
  simp only [div_eq_inv_mul, scale_margin _ _ _ _ (inv_pos.mpr h).le,
    mul_pos_iff_of_pos_left (inv_pos.mpr h)]

variable [Nonempty L] [DecidableEq L]

/-- The base form has no release. Every other form releases one ligand. -/
def release (i : Option L) (j : L) : ℤ := if i = some j then -1 else 0

private theorem exclusive_floor (d : L → ℝ) (hd : ∀ j, 0 ≤ d j)
    (i : L) (largest : ∀ j, d j ≤ d i) : formFloor release d = -d i := by
  let p (f : Option L) := ∑ j, (release f j : ℝ) * d j
  have hs (j : L) : p (some j) = -d j := by simp [p, release, ite_mul]
  change Finset.univ.inf' Finset.univ_nonempty p = -d i
  apply le_antisymm
  · exact (Finset.inf'_le p (Finset.mem_univ (some i))).trans_eq (hs i)
  · refine Finset.le_inf' _ _ fun f _ => ?_
    cases f with
    | none => simpa [p, release] using hd i
    | some j => rw [hs]; exact neg_le_neg (largest j)

/-- A linear combination with nonnegative weights spends each binder at
most once, even when several ligands have equal maximal weight. -/
theorem exclusive_margin (T : B → ℝ) (t d : L → ℝ) (hd : ∀ j, 0 ≤ d j)
    (i : L) (largest : ∀ j, d j ≤ d i) :
    margin T (fun _ => release) t d = ∑ j, t j * d j + (∑ b, T b) * d i := by
  simp only [margin, exclusive_floor d hd i largest, mul_neg, Finset.sum_neg_distrib,
    sub_neg_eq_add, Finset.sum_mul]

/-- Negative inventories consume the common capacity simultaneously. The
log weights need not be equal and the nonnegative totals need not vanish. -/
theorem exclusive_iff (T : B → ℝ) (hT : ∀ b, 0 ≤ T b) (capacity : 0 < ∑ b, T b)
    (a : B → Option L → ℝ) (t : L → ℝ) :
    (∃! u, total T a (fun _ => release) u = t) ↔
      0 < (∑ j, min (t j) 0) + ∑ b, T b := by
  constructor
  · rintro ⟨u, hu, _⟩
    by_cases neg : ∃ j, t j < 0
    · obtain ⟨j, hj⟩ := neg
      let d (l : L) := if t l < 0 then (1 : ℝ) else 0
      have hd (l : L) : 0 ≤ d l := by unfold d; split <;> norm_num
      have he : d j = 1 := if_pos hj
      have hm (l : L) : d l ≤ d j := by rw [he]; unfold d; split <;> norm_num
      have hn (l : L) : t l * d l = min (t l) 0 := by
        unfold d
        split
        · rename_i h; rw [mul_one, min_eq_left h.le]
        · rename_i h; rw [mul_zero, min_eq_right (not_lt.mp h)]
      obtain ⟨ε, hε, room⟩ := equilibrium_has_margin T hT a (fun _ => release) u
      have pos := Finset.sum_pos' (s := Finset.univ) (f := d) (fun l _ => hd l)
        ⟨j, Finset.mem_univ _, by rw [he]; norm_num⟩
      have strong := (mul_pos hε pos).trans_le (room d hd)
      simpa only [hu, exclusive_margin T t d hd j hm, hn, he, mul_one] using strong
    · push_neg at neg
      simpa only [min_eq_right (neg _), Finset.sum_const_zero, zero_add] using capacity
  · intro enough
    apply (existsUnique_equilibrium_iff T hT a (fun _ => release) t).mpr
    intro d hd
    obtain ⟨i, _, hmax⟩ := Finset.univ.exists_max_image d Finset.univ_nonempty
    have largest (j : L) := hmax j (Finset.mem_univ j)
    have positive : 0 < d i := by
      by_contra! hn
      have zero (j : L) := le_antisymm ((largest j).trans hn) (hd.1 j)
      have h := hd.2
      simp [zero] at h
    rw [exclusive_margin T t d hd.1 i largest]
    refine (mul_pos enough positive).trans_le ?_
    rw [add_mul, Finset.sum_mul]
    apply add_le_add_right
    exact Finset.sum_le_sum fun j _ =>
      (mul_le_mul_of_nonpos_left (largest j) (min_le_right (t j) 0)).trans
        (mul_le_mul_of_nonneg_right (min_le_left _ _) (hd.1 j))

open BindingEnsemble BindingResponse

omit [Nonempty L] in
private theorem mean_release (w : Option L → ℝ) (j : L) :
    mean w (fun i => (release i j : ℝ)) = -fraction w (some j) := by
  simp [mean, release, mul_ite]

omit [Nonempty L] in
private theorem sum_release (w : Option L → ℝ) :
    ∑ j, mean w (fun i => (release i j : ℝ)) = fraction w none - 1 := by
  have hp : 0 < ∑ i, Real.exp (w i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨none, Finset.mem_univ _⟩
  have hn : ∑ i, fraction w i = 1 := by
    simp only [fraction, ← Finset.sum_div, div_self hp.ne']
  rw [Fintype.sum_option] at hn
  simp only [mean_release, Finset.sum_neg_distrib]
  linarith

omit [Nonempty L] in
/-- Each release consumes one unit of capacity. The remaining inventory
is exactly the sum of free ligand and binder still in its base form. -/
theorem remaining_inventory (T : B → ℝ) (a : B → Option L → ℝ) (u : L → ℝ) :
    (∑ j, total T a (fun _ => release) u j) + ∑ b, T b =
      (∑ j, Real.exp (u j)) + ∑ b, T b *
        fraction (fun i => logWeight (a b i) (release i) u) none := by
  simp only [total, Finset.sum_add_distrib]
  rw [Finset.sum_comm (s := (Finset.univ : Finset L)) (t := (Finset.univ : Finset B))]
  simp only [← Finset.mul_sum, sum_release, mul_sub, mul_one, Finset.sum_sub_distrib]
  ring

omit [Nonempty L] in
/-- One binder. Given its base concentration, each free concentration
solves a scalar quadratic. No equality of the standard weights is needed. -/
theorem one_binder_balance (b : ℝ) (a : Option L → ℝ) (u : L → ℝ) (j : L) :
    let w := fun i => logWeight (a i) (release i) u
    let t := total (fun _ : Unit => b) (fun _ => a) (fun _ => release) u
    Real.exp (u j) * (Real.exp (u j) - t j) =
      b * fraction w none * Real.exp (a (some j) - a none) := by
  let w := fun i => logWeight (a i) (release i) u
  have hr : Real.exp (u j) * Real.exp (w (some j)) =
      Real.exp (w none) * Real.exp (a (some j) - a none) := by
    rw [← Real.exp_add, ← Real.exp_add]
    congr 1
    simp [w, logWeight, release, ite_mul]
  change Real.exp (u j) * (Real.exp (u j) -
    total (fun _ : Unit => b) (fun _ => a) (fun _ => release) u j) = _
  simp only [total, Fintype.sum_unique, mean_release, mul_neg, ← sub_eq_add_neg,
    sub_sub_cancel, fraction]
  change Real.exp (u j) * (b * (Real.exp (w (some j)) / ∑ i, Real.exp (w i))) =
    b * (Real.exp (w none) / ∑ i, Real.exp (w i)) * Real.exp (a (some j) - a none)
  rw [mul_left_comm, ← mul_div_assoc, hr]
  ring

/-- For three competing releases the uniform vertex has denominator 3.
A zero here rules out a strictly positive solution. -/
theorem third_margin (T : B → ℝ) (t : Fin 3 → ℝ) :
    margin T (fun _ => release) t (fun _ => 1 / 3) =
      ((∑ j, t j) + ∑ b, T b) / 3 := by
  rw [exclusive_margin T t (fun _ => 1 / 3) (by intro; norm_num) 0 (by intro; exact le_rfl),
    ← Finset.sum_mul]
  ring

end
end CellsProofs.Chemistry.BindingDirections

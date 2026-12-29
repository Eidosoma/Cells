import CellsProofs.Chemistry.BindingMultiplicity

/-! # The normalized margin for one mutually exclusive release per ligand

One binder has a base form and forms releasing kᵢ copies of ligand i.
For a proposed level h, each ligand below that level uses (h − tᵢ)/kᵢ
of the binder inventory. The level that uses the full inventory is the
minimum over all normalized directions. Concentrations are in mM. -/

namespace CellsProofs.Chemistry.BindingMargin

open BindingFeasibility BindingMultiplicity
noncomputable section

variable {L : Type*} [Fintype L] {k : L → ℕ} {t : L → ℝ} {B h : ℝ}

def demand (k : L → ℕ) (t : L → ℝ) (h : ℝ) : ℝ :=
  ∑ i, max (h - t i) 0 / (k i : ℝ)

def weight (k : L → ℕ) (t : L → ℝ) (h : ℝ) (i : L) : ℝ :=
  if t i < h then 1 / (k i : ℝ) else 0

theorem level_exists [Nonempty L] (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B) (t : L → ℝ) :
    ∃ h, demand k t h = B := by
  obtain ⟨i, _, low⟩ := Finset.univ.exists_min_image t Finset.univ_nonempty
  have lo : demand k t (t i) = 0 := by
    exact Finset.sum_eq_zero fun m hm => by
      rw [max_eq_right (sub_nonpos.mpr (low m hm)), zero_div]
  let c := t i + B * (k i : ℝ)
  have high : B ≤ demand k t c := by
    calc
      B = max (c - t i) 0 / (k i : ℝ) := by
        rw [show c - t i = B * (k i : ℝ) by unfold c; ring,
          max_eq_left (mul_pos hB (hk i)).le, mul_div_cancel_right₀ _ (hk i).ne']
      _ ≤ _ := Finset.single_le_sum (f := fun j => max (c - t j) 0 / (k j : ℝ))
        (fun j _ => div_nonneg (le_max_right _ _) (hk j).le) (Finset.mem_univ _)
  have cont : Continuous (demand k t) := by
    unfold demand
    fun_prop
  obtain ⟨u, _, hu⟩ := intermediate_value_Icc (a := t i) (b := c)
    (le_add_of_nonneg_right (mul_pos hB (hk i)).le) cont.continuousOn
    (show B ∈ Set.Icc _ _ from ⟨lo.trans_le hB.le, high⟩)
  exact ⟨u, hu⟩

theorem weight_sum_pos (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B)
    (same : demand k t h = B) : 0 < ∑ i, weight k t h i := by
  have active : ∃ i, t i < h := by
    by_contra! no
    have zero : demand k t h = 0 := Finset.sum_eq_zero fun m _ => by
      rw [max_eq_right (sub_nonpos.mpr (no m)), zero_div]
    exact hB.ne (zero.symm.trans same)
  obtain ⟨i, hi⟩ := active
  have first : 0 < weight k t h i := by simpa [weight, hi] using (hk i)
  refine first.trans_le (Finset.single_le_sum (f := weight k t h) ?_ (Finset.mem_univ i))
  intro m _
  unfold weight
  split
  · exact (one_div_pos.mpr (hk m)).le
  · exact le_rfl

variable [DecidableEq L]

def room (k : L → ℕ) (t : L → ℝ) (B : ℝ) : (L → ℝ) → ℝ :=
  margin (fun _ : Unit => B) (fun _ => counts k) t

private theorem floor_bound (k : L → ℕ) (d : L → ℝ) (i : L) :
    k i * d i ≤ -formFloor (counts k) d := by
  let q := fun f => ∑ j, (counts k f j : ℝ) * d j
  have temp := Finset.inf'_le q (Finset.mem_univ (some i))
  rw [show q (some i) = -((k i : ℝ) * d i) by simp [q,counts,ite_mul]] at temp
  exact le_neg.mpr temp

/-- A demand within budget provides a lower bound for every simplex direction. -/
theorem lower (hk : ∀ i, 0 < (k i : ℝ)) (budget : demand k t h ≤ B)
    (d : L → ℝ) (hd : d ∈ stdSimplex ℝ L) : h ≤ room k t B d := by
  let m := -formFloor (counts k) d
  have dm (i) : (k i : ℝ) * d i ≤ m := floor_bound k d i
  have nonneg : 0 ≤ m := by
    let q := fun f => ∑ j, (counts k f j : ℝ) * d j
    have temp := Finset.inf'_le q (Finset.mem_univ none)
    rw [show q none = 0 by simp [q,counts]] at temp
    exact neg_nonneg.mpr temp
  have lim (i) : (h - t i) * d i ≤ max (h - t i) 0 / (k i : ℝ) * m := by
    calc
      _ ≤ max (h - t i) 0 * d i :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) (hd.1 _)
      _ = max (h - t i) 0 / (k i : ℝ) * ((k i : ℝ) * d i) := by
        rw [← mul_assoc, div_mul_cancel₀ _ (hk i).ne']
      _ ≤ _ := mul_le_mul_of_nonneg_left (dm i)
        (div_nonneg (le_max_right _ _) (hk i).le)
  have tot : h - ∑ i, t i * d i ≤ B * m := calc
    _ = ∑ i, (h - t i) * d i := by
      simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, hd.2, mul_one]
    _ ≤ demand k t h * m := by
      rw [demand, Finset.sum_mul]
      exact Finset.sum_le_sum fun i _ => lim i
    _ ≤ _ := mul_le_mul_of_nonneg_right budget nonneg
  simp only [room, margin, Fintype.sum_unique]
  unfold m at tot
  linarith only [tot]

/-- Normalize only after constructing the active direction. Ligands
at or above the level get zero weight. -/
def direction (k : L → ℕ) (t : L → ℝ) (h : ℝ) (i : L) : ℝ :=
  (∑ j, weight k t h j)⁻¹ * weight k t h i

omit [DecidableEq L] in
theorem normalized (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B)
    (same : demand k t h = B) : direction k t h ∈ stdSimplex ℝ L := by
  have pos := weight_sum_pos hk hB same
  refine ⟨fun i => mul_nonneg (inv_pos.mpr pos).le ?_, ?_⟩
  · unfold weight
    split
    · exact (one_div_pos.mpr (hk i)).le
    · exact le_rfl
  · simp only [direction, ← Finset.mul_sum, inv_mul_cancel₀ pos.ne']

/-- The lower bound is attained at the level using the full binder pool. -/
theorem attained (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B) (same : demand k t h = B) :
    room k t B (direction k t h) = h := by
  refine le_antisymm ?_ (lower hk same.le _ (normalized hk hB same))
  let d := weight k t h
  have pos : 0 < ∑ i, d i := weight_sum_pos hk hB same
  have cap : -1 ≤ formFloor (counts k) d := by
    let q := fun f => ∑ i, (counts k f i : ℝ) * d i
    change -1 ≤ Finset.univ.inf' Finset.univ_nonempty q
    apply Finset.le_inf'
    intro f _
    cases f with
    | none => simp [q, counts]
    | some i =>
      rw [show q (some i) = -((k i : ℝ) * d i) by simp [q, counts, ite_mul]]
      by_cases active : t i < h
      · simp [d, weight, active, (hk i).ne']
      · simp [d, weight, active]
  have eq : h * (∑ i, d i) - ∑ i, t i * d i = B := by
    rw [← same, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [← sub_mul]
    by_cases active : t i < h
    · simp [d, weight, active, max_eq_left (sub_nonneg.mpr active.le), div_eq_mul_inv]
    · simp [d, weight, active, max_eq_right (sub_nonpos.mpr (not_lt.mp active))]
  unfold direction room
  rw [BindingDirections.scale_margin _ _ _ d (inv_pos.mpr pos).le, inv_mul_le_iff₀ pos]
  simp only [margin, Fintype.sum_unique]
  linarith only [eq, mul_le_mul_of_nonneg_left cap hB.le]

theorem minimum (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B) (same : demand k t h = B) :
    IsLeast (room k t B '' stdSimplex ℝ L) h :=
  ⟨⟨_, normalized hk hB same, attained hk hB same⟩, by
    rintro _ ⟨d, hd, rfl⟩
    exact lower hk same.le d hd⟩

omit [DecidableEq L] in
theorem unique_level [Nonempty L] (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B) (t : L → ℝ) :
    ∃! h, demand k t h = B := by
  classical
  obtain ⟨u, hu⟩ := level_exists hk hB t
  exact ⟨u, hu, fun _ hv => (minimum hk hB hv).unique (minimum hk hB hu)⟩

/-- This value is the signed feasibility margin for all log weights. -/
theorem equilibrium_iff (hk : ∀ i, 0 < (k i : ℝ)) (hB : 0 < B)
    (same : demand k t h = B) (a : Option L → ℝ) :
    (∃! u, BindingEquilibrium.total (fun _ : Unit => B) (fun _ => a)
      (fun _ => counts k) u = t) ↔ 0 < h := by
  rw [existsUnique_equilibrium_iff _ (fun _ => hB.le)]
  constructor
  · intro all
    rw [← attained hk hB same]
    exact all _ (normalized hk hB same)
  · exact fun pos d hd => pos.trans_le (lower hk same.le d hd)


section Example

/-- Three release counts. Binder and all target concentrations are 1 mM. -/
def copies : Fin 3 → ℕ := ![7, 9, 11]

private theorem seven (i : Fin 3) : (7 : ℝ) ≤ copies i := by
  fin_cases i <;> norm_num [copies]

theorem three_normalized :
    IsLeast (room copies (fun _ => 1) 1 '' stdSimplex ℝ (Fin 3)) (932/239) := by
  apply minimum (fun i => lt_of_lt_of_le (by norm_num) (seven i)) (by norm_num)
  norm_num [demand, Fin.sum_univ_three, show copies 0 = 7 by rfl,
    show copies 1 = 9 by rfl, show copies 2 = 11 by rfl, max_def]

private theorem positive_component (u : Fin 3 → ℕ) (hu : u ≠ 0) :
    ∃ i, (1 : ℝ) ≤ u i := by
  obtain ⟨i, hi⟩ : ∃ i, u i ≠ 0 := by
    by_contra! all
    exact hu (funext all)
  exact ⟨i, by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hi⟩

/-- Any nonzero integer direction costs at least its total weight
plus 7. Minimizing before restoring the scale picks a unit vector. -/
theorem raw_lower (u : Fin 3 → ℕ) (hu : u ≠ 0) :
    (∑ i, (u i : ℝ)) + 7 ≤ room copies (fun _ => 1) 1 (fun i => (u i : ℝ)) := by
  obtain ⟨i, one⟩ := positive_component u hu
  have low := (seven i).trans (le_mul_of_one_le_right (Nat.cast_nonneg _) one)
  have high := low.trans (floor_bound copies (fun i => (u i : ℝ)) i)
  simp only [room, margin, Fintype.sum_unique, one_mul]
  linarith only [high]

theorem raw_axis :
    room copies (fun _ => 1) 1 ![1, 0, 0] = 8 := by
  let d : Fin 3 → ℝ := ![1, 0, 0]
  have lo : -7 ≤ formFloor (counts copies) d := by
    let q := fun f => ∑ i, (counts copies f i : ℝ) * d i
    change -7 ≤ Finset.univ.inf' Finset.univ_nonempty q
    apply Finset.le_inf'
    intro f _
    cases f with
    | none => simp [q, counts]
    | some i =>
      rw [show q (some i) = -((copies i : ℝ) * d i) by simp [q, counts, ite_mul]]
      fin_cases i <;> norm_num [copies, d]
  have eq : formFloor (counts copies) d = -7 := by
    apply le_antisymm _ lo
    have hi := floor_bound copies d 0
    norm_num [copies, d] at hi ⊢
    linarith only [hi]
  change room copies (fun _ => 1) 1 d = _
  simp only [room, margin, Fintype.sum_unique, eq]
  norm_num [Fin.sum_univ_three, show d 0 = 1 by rfl, show d 1 = 0 by rfl,
    show d 2 = 0 by rfl]

theorem raw_minimizer (u : Fin 3 → ℕ) (hu : u ≠ 0)
    (best : room copies (fun _ => 1) 1 (fun i => (u i : ℝ)) ≤ 8) :
    (∑ i, (u i : ℝ)) = 1 ∧ room copies (fun _ => 1) 1 (fun i => (u i : ℝ)) = 8 := by
  have low := raw_lower u hu
  have one : (1 : ℝ) ≤ ∑ i, (u i : ℝ) := by
    obtain ⟨i, hi⟩ := positive_component u hu
    exact hi.trans
      (Finset.single_le_sum (f := fun i => (u i : ℝ))
        (fun j _ => Nat.cast_nonneg _) (Finset.mem_univ i))
  constructor <;> linarith only [one, low, best]

end Example

end
end CellsProofs.Chemistry.BindingMargin

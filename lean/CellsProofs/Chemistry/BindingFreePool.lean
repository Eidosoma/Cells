import CellsProofs.Chemistry.BindingFeasibility

/-! # Free concentrations for ligands competing for one binding site

Use mM throughout. A binder is either empty or holds one copy of one
ligand. With total Tᵢ and association coefficient Kᵢ in this frame the
free ligand is Tᵢ/(1 + Kᵢ b), where b is the empty binder concentration.
Conservation reduces the entire problem to one decreasing function of b.
The interval test allows outward bounds on the coefficients as well. -/

namespace CellsProofs.Chemistry.BindingFreePool

open BindingEnsemble BindingResponse BindingEquilibrium Real
noncomputable section

variable {L : Type*} [Fintype L]

def free (T K : L → ℝ) (b : ℝ) (j : L) : ℝ := T j / (1 + K j * b)

def available (B : ℝ) (T K : L → ℝ) (b : ℝ) : ℝ :=
  B - ∑ j, T j + ∑ j, free T K b j

section Ensemble
variable [DecidableEq L]

def counts (i : Option L) (j : L) : ℤ := if i = some j then 1 else 0

def affinity (a : Option L → ℝ) (j : L) : ℝ := exp (a (some j) - a none)

def empty (B : ℝ) (a : Option L → ℝ) (u : L → ℝ) : ℝ :=
  B * fraction (fun i => logWeight (a i) (counts i) u) none

def inventory (B : ℝ) (a : Option L → ℝ) (u : L → ℝ) : L → ℝ :=
  total (fun _ : Unit => B) (fun _ => a) (fun _ => counts) u

/-- The unoccupied form supplies the zero-count base in the general
existence and uniqueness theorem. -/
theorem solution {B : ℝ} (hB : 0 < B) (a : Option L → ℝ)
    {T : L → ℝ} (hT : ∀ j, 0 < T j) : ∃! u, inventory B a u = T :=
  BindingFeasibility.positive_totals_admit_equilibrium
    (fun _ : Unit => B) (fun _ => hB.le) (fun _ => a) (fun _ => counts)
    T hT (fun _ => ⟨none, by simp [counts]⟩)

/-- Eliminate the occupied forms from the actual log-weight balances.
The base log weight may be nonzero. -/
theorem reduction {B : ℝ} (hB : 0 < B) (a : Option L → ℝ)
    {u T : L → ℝ} (ht : inventory B a u = T) :
    let b := empty B a u
    0 < b ∧ (∀ j, exp (u j) = free T (affinity a) b j) ∧
      available B T (affinity a) b = b := by
  let w := fun i => logWeight (a i) (counts i) u
  have hz : 0 < ∑ i, exp (w i) :=
    Finset.sum_pos (fun _ _ => exp_pos _) ⟨none, Finset.mem_univ _⟩
  have hb : 0 < empty B a u := mul_pos hB (div_pos (exp_pos (w none)) hz)
  have htj (j : L) : T j = exp (u j) + B * fraction w (some j) := by
    rw [← ht]
    simp [inventory, total, mean, counts, mul_ite, w]
  have hx (j : L) : exp (u j) = free T (affinity a) (empty B a u) j := by
    have hr : exp (u j) * affinity a j * exp (w none) = exp (w (some j)) := by
      rw [affinity, ← exp_add, ← exp_add]
      congr 1
      simp [w, logWeight, counts, ite_mul]
      ring
    have ha : 0 < affinity a j := exp_pos _
    rw [free, eq_div_iff (by positivity), htj]
    change exp (u j) * (1 + affinity a j * (B * fraction w none)) = _
    simp only [fraction, ← hr]
    ring
  have mass : ∑ i, fraction w i = 1 := by
    simp only [fraction, ← Finset.sum_div, div_self hz.ne']
  rw [Fintype.sum_option] at mass
  refine ⟨hb, hx, ?_⟩
  unfold available
  simp_rw [← hx, htj, Finset.sum_add_distrib, ← Finset.mul_sum]
  change _ = B * fraction w none
  linear_combination -B * mass

end Ensemble

variable {T K K₀ K₁ : L → ℝ} {b B l h : ℝ}

omit [Fintype L] in
/-- For two competitors in the same mixture the empty binder cancels
from the ratio of bound-to-free concentrations. -/
theorem selectivity (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 < K j)
    (hb : 0 < b) (i j : L) :
    ((T i - free T K b i) / free T K b i) /
    ((T j - free T K b j) / free T K b j) = K i / K j := by
  have odds (k : L) : (T k - free T K b k) / free T K b k = K k*b := by
    have ht := hT k
    have hk := hK k
    unfold free
    field_simp
    ring
  rw [odds, odds, mul_div_mul_right _ _ hb.ne']

/-- The unbound excess r is B − ∑ Tᵢ and d bounds the dissociation
concentrations 1/Kᵢ. Equality holds on both sides for a single common K. -/
theorem quadratic (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 < K j)
    (hb : 0 < b) (root : available B T K b = b)
    {d D : ℝ} (bound : ∀ j, d ≤ 1 / K j ∧ 1 / K j ≤ D) :
    let z := ∑ j, T j / K j
    let r := B - ∑ j, T j
    r ≤ b ∧ (b+d)*(b-r) ≤ z ∧ z ≤ (b+D)*(b-r) := by
  have hf (j : L) : 0 < free T K b j :=
    div_pos (hT j) (add_pos zero_lt_one (mul_pos (hK j) hb))
  have each (j : L) : T j / K j = (b + 1 / K j) * free T K b j := by
    have hk := hK j
    unfold free
    field_simp
    ring
  have total : b - (B - ∑ j, T j) = ∑ j, free T K b j := by
    unfold available at root
    linarith
  dsimp only
  refine ⟨sub_nonneg.mp (total.symm ▸ Finset.sum_nonneg (fun j _ => (hf j).le)), ?_⟩
  rw [total, Finset.mul_sum, Finset.mul_sum]
  simp_rw [each]
  exact ⟨Finset.sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_right (add_le_add le_rfl (bound i).1) (hf i).le,
    Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_right (add_le_add le_rfl (bound i).2) (hf i).le⟩

/-- The positive branch of (b+d)(b-r) = z. A negative lower bound
is harmless because an empty binder concentration is positive. -/
def endpoint (r d z : ℝ) : ℝ := (r - d + √((r+d)^2 + 4*z)) / 2

/-- Completing the square gives an interval on either side of equal
totals. The sign of the excess must be preserved when forming it. -/
theorem direct {r d D z : ℝ} (hb : 0 < b) (hr : r ≤ b) (hd : 0 ≤ d)
    (low : (b+d)*(b-r) ≤ z) (high : z ≤ (b+D)*(b-r)) (hD : 0 ≤ D) :
    endpoint r D z ≤ b ∧ b ≤ endpoint r d z := by
  have hz : 0 ≤ z := le_trans (mul_nonneg (by positivity) (sub_nonneg.mpr hr)) low
  have h₁ : √((r+D)^2 + 4*z) ≤ 2*b+D-r :=
    sqrt_le_iff.mpr ⟨by linarith, by linarith only [high]⟩
  have h₂ : 2*b+d-r ≤ √((r+d)^2 + 4*z) :=
    (le_sqrt (by linarith) (by positivity)).mpr (by linarith only [low])
  unfold endpoint
  constructor <;> linarith

/-- At exact stoichiometry the free ligands sum to b. A single
square root gives a bound even when those free amounts are below a
rounding unit at the measured totals. -/
theorem balanced (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 < K j)
    (hb : 0 < b) (root : available (∑ j, T j) T K b = b)
    {D : ℝ} (hd : 0 ≤ D) (bound : ∀ j, 1 / K j ≤ D) :
    let z := ∑ j, T j / K j
    √z - D/2 ≤ b ∧ b ≤ √z := by
  obtain ⟨_, lower, upper⟩ := quadratic hT hK hb root
    (fun j => ⟨(one_div_pos.mpr (hK j)).le, bound j⟩)
  simp only [sub_self, sub_zero, add_zero] at lower upper
  have hz := (mul_pos hb hb).le.trans lower
  exact ⟨sub_le_iff_le_add.mpr (sqrt_le_iff.mpr ⟨by positivity, by nlinarith [sq_nonneg D]⟩),
    (le_sqrt hb.le hz).mpr (by nlinarith)⟩

omit [Fintype L] in
/-- Both the coefficient and the amount of empty binder can be
enclosed before division. -/
theorem free_order (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K₀ j)
    (hk : ∀ j, K₀ j ≤ K₁ j) (hl : 0 ≤ l) (hh : l ≤ h) (j : L) :
    free T K₁ h j ≤ free T K₀ l j := by
  exact div_le_div_of_nonneg_left (hT j).le
    (add_pos_of_pos_of_nonneg zero_lt_one (mul_nonneg (hK j) hl))
    (add_le_add le_rfl (mul_le_mul (hk j) hh hl ((hK j).trans (hk j))))

theorem available_order (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K₀ j)
    (hk : ∀ j, K₀ j ≤ K₁ j) (hl : 0 ≤ l) (hh : l ≤ h) :
    available B T K₁ h ≤ available B T K₀ l :=
  add_le_add le_rfl (Finset.sum_le_sum fun j _ => free_order hT hK hk hl hh j)

/-- One evaluation brackets the true empty binder concentration. A
negative trial image can be replaced by zero. -/
theorem bracket (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j)
    (hb : 0 < b) (root : available B T K b = b) {t : ℝ} (ht : 0 ≤ t) :
    max 0 (min t (available B T K t)) ≤ b ∧ b ≤ max t (available B T K t) := by
  refine ⟨max_le hb.le ?_, ?_⟩
  · rcases le_total t b with h | h
    · exact (min_le_left _ _).trans h
    · exact (min_le_right _ _).trans
        ((available_order hT hK (fun _ => le_rfl) hb.le h).trans_eq root)
  · rcases le_total t b with h | h
    · exact le_max_of_le_right (root.symm.trans_le (available_order hT hK (fun _ => le_rfl) ht h))
    · exact le_max_of_le_left h

/-- The numerator and denominator coefficients can be rounded in
opposite directions to bound a secant factor. -/
def factor (T N K : L → ℝ) (t b : ℝ) : ℝ :=
  1 + ∑ j, N j * free T K t j / (1 + K j*b)

/-- The residual at any trial is the error in the empty binder times
a positive factor. No subtraction of nearby free concentrations is needed. -/
theorem secant (hK : ∀ j, 0 ≤ K j) (hb : 0 ≤ b)
    (root : available B T K b = b) {t : ℝ} (ht : 0 ≤ t) :
    available B T K t - t = (b-t) * factor T K K t b := by
  have each (j : L) : free T K t j - free T K b j =
      (b-t) * (K j * free T K t j / (1 + K j*b)) := by
    have hk := hK j
    unfold free
    field_simp
    ring
  have diff : available B T K t - available B T K b =
      (b-t) * (factor T K K t b - 1) := by
    rw [available, available, add_sub_add_left_eq_sub, factor, add_sub_cancel_left,
      ← Finset.sum_sub_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => each j
  linarith only [diff, root]

private lemma factor_order {N M : L → ℝ} {t : ℝ}
    (hT : ∀ j, 0 < T j) (hN : ∀ j, 0 ≤ N j) (hNM : ∀ j, N j ≤ M j)
    (hK : ∀ j, 0 ≤ K₀ j) (hk : ∀ j, K₀ j ≤ K₁ j)
    (ht : 0 ≤ t) (hl : 0 ≤ l) (hh : l ≤ h) :
    factor T N K₁ t h ≤ factor T M K₀ t l := by
  apply add_le_add le_rfl
  apply Finset.sum_le_sum
  intro j _
  have hn := hN j
  have hm := hn.trans (hNM j)
  have hf : 0 ≤ free T K₀ t j :=
    div_nonneg (hT j).le (by have := hK j; positivity)
  exact div_le_div₀ (mul_nonneg hm hf)
    (mul_le_mul_of_nonneg_left (free_order hT hK hk ht le_rfl j) hn |>.trans
      (mul_le_mul_of_nonneg_right (hNM j) hf))
    (by have := hK j; positivity)
    (add_le_add le_rfl (mul_le_mul (hk j) hh hl ((hK j).trans (hk j))))

/-- Tighten a bracket in one pass even if the residual straddles zero.
The two denominator bounds use the old bracket throughout. -/
theorem tighten (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K₀ j)
    (low : ∀ j, K₀ j ≤ K j) (high : ∀ j, K j ≤ K₁ j)
    (root : available B T K b = b) {t : ℝ} (ht : 0 ≤ t)
    (hl : 0 ≤ l) (inside : l ≤ b ∧ b ≤ h) :
    let f := factor T K₀ K₁ t h
    let g := factor T K₁ K₀ t l
    let m := available B T K₁ t - t
    let n := available B T K₀ t - t
    t + min (m/f) (m/g) ≤ b ∧ b ≤ t + max (n/f) (n/g) := by
  have hk (j : L) := (hK j).trans (low j)
  have hb := hl.trans inside.1
  have hf : 0 < factor T K₀ K₁ t h := by
    apply add_pos_of_pos_of_nonneg zero_lt_one
    apply Finset.sum_nonneg
    intro j _
    have := hK j
    have := (hk j).trans (high j)
    have := hT j
    have := hb.trans inside.2
    unfold free
    positivity
  have le₁ := factor_order hT hK low hk high ht hb inside.2
  have le₂ := factor_order hT hk high hK low ht hl inside.1
  have hg := hf.trans_le (le₁.trans le₂)
  have lower := sub_le_sub (available_order (B := B) hT hk high ht le_rfl) (le_refl t)
  have upper := sub_le_sub (available_order (B := B) hT hK low ht le_rfl) (le_refl t)
  have mid := secant hk hb root ht
  dsimp only
  rw [add_comm t, ← le_sub_iff_add_le, add_comm t, ← sub_le_iff_le_add]
  rcases le_total t b with htb | hbt
  · have hp := sub_nonneg.mpr htb
    exact ⟨min_le_of_right_le ((div_le_iff₀ hg).mpr
      (lower.trans (mid.le.trans (mul_le_mul_of_nonneg_left le₂ hp)))),
      le_max_of_le_left ((le_div_iff₀ hf).mpr
        ((mul_le_mul_of_nonneg_left le₁ hp).trans (mid.ge.trans upper)))⟩
  · have hn := sub_nonpos.mpr hbt
    exact ⟨min_le_of_left_le ((div_le_iff₀ hf).mpr
      (lower.trans (mid.le.trans (mul_le_mul_of_nonpos_left le₁ hn)))),
      le_max_of_le_right ((le_div_iff₀ hg).mpr
        ((mul_le_mul_of_nonpos_left le₂ hn).trans (mid.ge.trans upper)))⟩

/-- Opposite signs at outward endpoints certify the base interval. No
assumption about how the two endpoints were obtained is needed. -/
theorem enclose (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K₀ j)
    (low : ∀ j, K₀ j ≤ K j) (high : ∀ j, K j ≤ K₁ j)
    (hb : 0 < b) (root : available B T K b = b) (hh : 0 ≤ h)
    (left : l ≤ available B T K₁ l) (right : available B T K₀ h ≤ h) :
    l ≤ b ∧ b ≤ h := by
  have hk (j : L) := (hK j).trans (low j)
  constructor
  · apply le_of_not_gt
    intro hbl
    exact not_le_of_gt hbl (left.trans ((available_order hT hk high hb.le hbl.le).trans_eq root))
  · apply le_of_not_gt
    intro hbh
    exact not_le_of_gt hbh (root.symm.trans_le ((available_order hT hK low hh hbh.le).trans right))

omit [Fintype L] in
/-- An empty-binder interval encloses every free ligand. -/
theorem component (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K₀ j)
    (low : ∀ j, K₀ j ≤ K j) (high : ∀ j, K j ≤ K₁ j) (hl : 0 ≤ l)
    (inside : l ≤ b ∧ b ≤ h) (j : L) :
    free T K₁ h j ≤ free T K b j ∧ free T K b j ≤ free T K₀ l j :=
  ⟨free_order hT (fun i => (hK i).trans (low i)) high (hl.trans inside.1) inside.2 j,
    free_order hT hK low hl inside.1 j⟩

/-- A directly usable certificate at the log-weight equilibrium. The
test needs just the totals and two signs at the supplied endpoints. -/
theorem at_equilibrium [DecidableEq L] (hB : 0 < B) (a : Option L → ℝ)
    (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K₀ j)
    (low : ∀ j, K₀ j ≤ affinity a j) (high : ∀ j, affinity a j ≤ K₁ j)
    (hl : 0 ≤ l) (hh : 0 ≤ h)
    (left : l ≤ available B T K₁ l) (right : available B T K₀ h ≤ h)
    {u : L → ℝ} (ht : inventory B a u = T) (j : L) :
    free T K₁ h j ≤ exp (u j) ∧ exp (u j) ≤ free T K₀ l j := by
  obtain ⟨hb, sol, root⟩ := reduction hB a ht
  rw [sol j]
  exact component hT hK low high hl (enclose hT hK low high hb root hh left right) j

/-- The same inequalities work when the reported value itself is
enclosed, for example when exponentiating an exported log. -/
theorem certify {x y lo hi a z ε : ℝ} (range : lo ≤ x ∧ x ≤ hi)
    (trial : a ≤ y ∧ y ≤ z) (he : ε ∈ Set.Icc (0 : ℝ) 1)
    (ha : (1-ε)*hi ≤ a) (hz : z ≤ (1+ε)*lo) : |y-x| ≤ ε*x := by
  rw [abs_le]
  constructor
  · linarith only [mul_le_mul_of_nonneg_left range.2 (sub_nonneg.mpr he.2), ha, trial.1]
  · linarith only [mul_le_mul_of_nonneg_left range.1 (by linarith [he.1] : 0 ≤ 1+ε), hz, trial.2]

theorem exclude {x y lo hi a z ε : ℝ} (range : lo ≤ x ∧ x ≤ hi)
    (trial : a ≤ y ∧ y ≤ z) (he : ε ∈ Set.Icc (0 : ℝ) 1)
    (far : z < (1-ε)*lo ∨ (1+ε)*hi < a) : ε*x < |y-x| := by
  rcases far with h | h
  · exact lt_of_lt_of_le (by
      linarith only [mul_le_mul_of_nonneg_left range.1 (sub_nonneg.mpr he.2), h, trial.2])
      (neg_le_abs (y-x))
  · exact lt_of_lt_of_le (by
      linarith only [mul_le_mul_of_nonneg_left range.2 (by linarith [he.1] : 0 ≤ 1+ε), h, trial.1])
      (le_abs_self (y-x))

end
end CellsProofs.Chemistry.BindingFreePool

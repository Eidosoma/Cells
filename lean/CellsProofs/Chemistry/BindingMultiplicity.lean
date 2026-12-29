import CellsProofs.Chemistry.BindingDirections

/-! # Exclusive release of different numbers of ligands

One 1 mM binder has a base form and one form per ligand. Form j releases
k j copies of ligand j relative to the base. All log weights are zero
in the mM frame. The stored targets t are negative. Divide each balance
by its own release count before summing. This gives both an existence
test and bounds on the accuracy of a trial vector. -/

namespace CellsProofs.Chemistry.BindingMultiplicity

open BindingFeasibility BindingEquilibrium BindingResponse BindingEnsemble
noncomputable section

variable {L : Type*} [Fintype L] {k : L → ℕ} {t x y : L → ℝ} {b : ℝ}

/-- The free contribution to binder inventory, in mM. -/
def pool (k : L → ℕ) (x : L → ℝ) : ℝ := ∑ j, x j / k j

/-- Each form estimates the same base concentration at equilibrium. -/
def estimate (n : ℕ) (t z : ℝ) : ℝ := (z - t) / n * z ^ n

structure Balance (k : L → ℕ) (t x : L → ℝ) (b : ℝ) : Prop where
  mult : ∀ j, 0 < (k j : ℝ)
  negative : ∀ j, t j < 0
  free : ∀ j, 0 < x j
  base : 0 < b
  room : b + pool k x = 1 + pool k t
  form : ∀ j, estimate (k j) (t j) (x j) = b
  bounded : ∀ j, (x j - t j) / k j ≤ 1

section Law
variable [DecidableEq L]

def counts (k : L → ℕ) (i : Option L) (j : L) : ℤ :=
  if i = some j then -(k j : ℤ) else 0

def weights (k : L → ℕ) (u : L → ℝ) (i : Option L) : ℝ :=
  logWeight 0 (counts k i) u

def inventory (k : L → ℕ) (u : L → ℝ) : L → ℝ :=
  total (fun _ : Unit => 1) (fun _ _ => 0) (fun _ => counts k) u

/-- Divide each signed balance by its release count. The remaining
capacity equals the base plus the weighted free concentrations. -/
theorem of_equilibrium (hk : ∀ j, 0 < (k j : ℝ)) (ht : ∀ j, t j < 0)
    {u : L → ℝ} (hu : inventory k u = t) :
    Balance k t (fun j => Real.exp (u j)) (fraction (weights k u) none) := by
  let w := weights k u
  have den : 0 < ∑ i, Real.exp (w i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨none, Finset.mem_univ _⟩
  have prob (i) : 0 < fraction w i := div_pos (Real.exp_pos _) den
  have norm : ∑ i, fraction w i = 1 := by
    simp only [fraction, ← Finset.sum_div, div_self den.ne']
  have one (j : L) : (Real.exp (u j) - t j) / k j = fraction w (some j) := by
    rw [← hu, div_eq_iff (hk j).ne']
    simp [inventory, total, mean, w, weights, counts, mul_ite]
    exact Or.inl rfl
  refine ⟨hk,ht,fun j => Real.exp_pos _,prob none,?_,?_,?_⟩
  · rw [Fintype.sum_option] at norm
    simp_rw [← one,sub_div] at norm
    rw [Finset.sum_sub_distrib] at norm
    change fraction w none + (pool k (fun j => Real.exp (u j)) - pool k t) = 1 at norm
    linarith
  · intro j
    change (Real.exp (u j) - t j) / k j * Real.exp (u j) ^ k j = fraction w none
    rw [one, ← Real.exp_nat_mul, fraction, fraction, div_mul_eq_mul_div, ← Real.exp_add]
    simp [w, weights, logWeight, counts, ite_mul]
  · intro j
    rw [one, ← norm]
    exact Finset.single_le_sum (fun i _ => (prob i).le) (Finset.mem_univ _)

private theorem floor_eq (d : L → ℝ) (hd : ∀ j, 0 ≤ d j) (i : L)
    (maxi : ∀ j, k j * d j ≤ k i * d i) :
    formFloor (counts k) d = -((k i : ℝ) * d i) := by
  let p (f : Option L) := ∑ j, (counts k f j : ℝ) * d j
  have hs (j : L) : p (some j) = -((k j : ℝ) * d j) := by simp [p, counts, ite_mul]
  change Finset.univ.inf' Finset.univ_nonempty p = _
  apply le_antisymm
  · exact (Finset.inf'_le p (Finset.mem_univ (some i))).trans_eq (hs i)
  · refine Finset.le_inf' _ _ fun f _ => ?_
    cases f with
    | none => simpa [p, counts] using mul_nonneg (Nat.cast_nonneg (α := ℝ) (k i)) (hd i)
    | some j => rw [hs]; exact neg_le_neg (maxi j)

/-- Strict positivity of the remaining inventory characterizes the unique
equilibrium. The limiting direction is proportional to the reciprocal counts. -/
theorem exists_iff [Nonempty L] (hk : ∀ j, 0 < (k j : ℝ)) (ht : ∀ j, t j < 0) :
    (∃! u, inventory k u = t) ↔ 0 < 1 + pool k t := by
  constructor
  · rintro ⟨u,hu,_⟩
    have h := of_equilibrium hk ht hu
    rw [← h.room]
    exact add_pos_of_pos_of_nonneg h.base
      (Finset.sum_nonneg fun i _ => (div_pos (h.free i) (hk i)).le)
  · intro h
    apply (existsUnique_equilibrium_iff (fun _ : Unit => 1) (by simp)
      (fun _ _ => 0) (fun _ => counts k) t).mpr
    intro d hd
    obtain ⟨i,_,hm⟩ := Finset.univ.exists_max_image (fun j => k j * d j) Finset.univ_nonempty
    have maxi (j : L) : k j * d j ≤ k i * d i := hm j (Finset.mem_univ j)
    have pos : 0 < k i * d i := by
      by_contra! h0
      have hz (j : L) : d j = 0 := le_antisymm
        (le_of_mul_le_mul_left (by rw [mul_zero]; exact (maxi j).trans h0) (hk j)) (hd.1 j)
      have := hd.2
      simp [hz] at this
    simp only [margin, Fintype.sum_unique, one_mul, floor_eq d hd.1 i maxi, sub_neg_eq_add]
    refine (mul_pos h pos).trans_le ?_
    rw [add_mul, one_mul, add_comm, pool, Finset.sum_mul]
    apply add_le_add_right
    refine Finset.sum_le_sum fun j _ => ?_
    rw [div_mul_eq_mul_div, div_le_iff₀ (hk j)]
    simpa only [mul_assoc,mul_comm (d j)] using mul_le_mul_of_nonpos_left (maxi j) (ht j).le

end Law

/-- No release form can use more than the whole binder. Since xᵢ/kᵢ ≤ R,
the missing base fraction cannot fill an arbitrarily large inventory gap. -/
theorem base_cap (h : Balance k t x b) (i : L) :
    b ≤ ((k i : ℝ) * (1 + pool k t)) ^ k i := by
  have hxi : x i / k i ≤ pool k x :=
    Finset.single_le_sum (f := fun j => x j / k j)
      (fun j _ => (div_pos (h.free j) (h.mult j)).le) (Finset.mem_univ i)
  have hx : x i ≤ k i * (1 + pool k t) := by
    rw [mul_comm, ← div_le_iff₀ (h.mult i), ← h.room]
    exact hxi.trans (le_add_of_nonneg_left h.base.le)
  calc
    b = (x i - t i) / k i * x i ^ k i := (h.form i).symm
    _ ≤ 1 * x i ^ k i := mul_le_mul_of_nonneg_right (h.bounded i)
         (pow_nonneg (h.free i).le _)
    _ ≤ _ := by rw [one_mul]; exact pow_le_pow_left₀ (h.free i).le hx _

private theorem lower_pool {a : ℝ} (hk : ∀ j, 0 < (k j : ℝ))
    (le : ∀ j, a * x j ≤ y j) : a * pool k x ≤ pool k y := by
  rw [pool, pool, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (le i) (hk i).le

/-- Necessary bounds for a componentwise relative error of at most ε.
The bound B can be the smallest of the caps from `base_cap`. -/
theorem necessary (h : Balance k t x b) {B ε : ℝ} (hb : b ≤ B)
    (he : ε ∈ Set.Icc (0 : ℝ) 1)
    (trial : ∀ j, |y j - x j| ≤ ε * x j) :
    (1 - ε) * (1 + pool k t - B) ≤ pool k y ∧
      pool k y ≤ (1 + ε) * (1 + pool k t) := by
  have bounds (j : L) := abs_le.mp (trial j)
  constructor
  · have small : 1 + pool k t - B ≤ pool k x := by rw [← h.room]; linarith
    refine (mul_le_mul_of_nonneg_left small (sub_nonneg.mpr he.2)).trans
      (lower_pool h.mult fun i => ?_)
    linarith [(bounds i).1]
  · have big : pool k x ≤ 1 + pool k t := by rw [← h.room]; exact le_add_of_nonneg_left h.base.le
    refine le_trans ?_ (mul_le_mul_of_nonneg_left big (by linarith [he.1] : 0 ≤ 1 + ε))
    rw [pool, pool, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (by linarith [(bounds i).2]) (h.mult i).le

private theorem inc {n : ℕ} {d : ℝ} (hn : 0 < (n : ℝ)) (hd : d < 0) :
    StrictMonoOn (estimate n d) (Set.Ioi 0) := by
  intro x hx y hy lt
  exact mul_lt_mul_of_nonneg_of_pos (div_lt_div_of_pos_right (sub_lt_sub_right lt _) hn)
    (pow_le_pow_left₀ (le_of_lt hx) lt.le n)
    (div_nonneg (sub_nonneg.mpr (hd.le.trans (le_of_lt hx))) hn.le)
    (pow_pos hy _)

private theorem witness [Nonempty L] {a : ℝ} (hk : ∀ j, 0 < (k j : ℝ))
    (small : a * pool k y ≤ pool k x) : ∃ i, a * y i ≤ x i := by
  by_contra! lt
  apply not_lt_of_ge small
  rw [pool, pool, Finset.mul_sum]
  refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => ?_
  rw [← mul_div_assoc]
  exact div_lt_div_of_pos_right (lt i) (hk i)

variable [Nonempty L]

/-- A lower and an upper rescaling of the trial vector bracket the base
amount, even though different coordinates may witness the two bounds. -/
theorem bracket (h : Balance k t x b) (hy : ∀ j, 0 < y j)
    {a c lo hi : ℝ} (ha : 0 < a) (hc : 0 < c)
    (lower : a * pool k y ≤ pool k x) (upper : pool k x ≤ c * pool k y)
    (hl : ∀ j, lo ≤ estimate (k j) (t j) (a * y j))
    (hh : ∀ j, estimate (k j) (t j) (c * y j) ≤ hi) :
    lo ≤ b ∧ b ≤ hi := by
  obtain ⟨i,hi'⟩ := witness h.mult lower
  have ex : ∃ j, x j ≤ c * y j := by
    by_contra! lt
    apply not_lt_of_ge upper
    rw [pool, pool, Finset.mul_sum]
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun j _ => ?_
    rw [← mul_div_assoc]
    exact div_lt_div_of_pos_right (lt j) (h.mult j)
  obtain ⟨j,hj⟩ := ex
  constructor
  · rw [← h.form i]
    exact (hl i).trans ((inc (h.mult i) (h.negative i)).monotoneOn
      (mul_pos ha (hy i)) (h.free i) hi')
  · rw [← h.form j]
    exact le_trans ((inc (h.mult j) (h.negative j)).monotoneOn
      (h.free j) (mul_pos hc (hy j)) hj) (hh j)

/-- Sufficient componentwise test with only the saved concentrations, a
base cap and the target inventory as inputs. No solver iterate is needed. -/
theorem certify (h : Balance k t x b) (hy : ∀ j, 0 < y j)
    {B lo hi ε : ℝ} (hb : b ≤ B) (cap : B < 1 + pool k t) (he : ε ∈ Set.Ico (0 : ℝ) 1)
    (low : ∀ j, lo ≤ estimate (k j) (t j) ((1 + pool k t - B) / pool k y * y j))
    (high : ∀ j, estimate (k j) (t j) ((1 + pool k t) / pool k y * y j) ≤ hi)
    (inner : ∀ j, estimate (k j) (t j) (y j / (1 + ε)) ≤ lo)
    (outer : ∀ j, hi ≤ estimate (k j) (t j) (y j / (1 - ε))) (j : L) :
    |y j - x j| ≤ ε * x j := by
  have py : 0 < pool k y :=
    Finset.sum_pos (fun i _ => div_pos (hy i) (h.mult i)) Finset.univ_nonempty
  have hr := (h.base.trans_le hb).trans cap
  obtain ⟨l,r⟩ := bracket h hy (div_pos (sub_pos.mpr cap) py) (div_pos hr py)
    (by rw [div_mul_cancel₀ _ py.ne', ← h.room]; linarith)
    (by rw [div_mul_cancel₀ _ py.ne', ← h.room]; linarith [h.base]) low high
  have hp : 0 < 1 + ε := by linarith [he.1]
  have hm : 0 < 1 - ε := sub_pos.mpr he.2
  have mono := inc (h.mult j) (h.negative j)
  have small : y j / (1 + ε) ≤ x j :=
    (mono.le_iff_le (div_pos (hy j) hp) (h.free j)).mp
      ((inner j).trans (l.trans (h.form j).ge))
  have large : x j ≤ y j / (1 - ε) :=
    (mono.le_iff_le (h.free j) (div_pos (hy j) hm)).mp
      ((h.form j).le.trans (r.trans (outer j)))
  rw [div_le_iff₀ hp] at small
  rw [le_div_iff₀ hm] at large
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- The three cases of the reader lie one stored step below the boundary,
exactly at it and one step above it. Only the third coordinate changes. -/
theorem room_three {a c d : ℕ} (ha : 0 < (a : ℝ)) (hc : 0 < (c : ℝ))
    (hd : 0 < (d : ℝ)) (δ : ℝ) :
    1 + pool ![a,c,d] ![-(a : ℝ)/4,-(c : ℝ)/4,-(d : ℝ)/2 + δ] = δ / d := by
  simp only [pool, Fin.sum_univ_three]
  norm_num [Matrix.cons_val_two]
  field_simp
  ring

/-- The direction (234,13,9)/256 has an exact binary representation,
but the first free concentration at the positive neighbor lies below
half the least positive binary64 amount in mM. -/
theorem underflow {z : Fin 3 → ℝ}
    (h : Balance ![1,18,26] ![-1/4,-18/4,-13 + 1/2^49] z b) :
    z 0 < 1 / 2^1075 := by
  have bound := base_cap h 2
  have first := h.form 0
  norm_num [pool, Fin.sum_univ_three, Matrix.cons_val_two] at bound
  norm_num [estimate] at first
  nlinarith [sq_nonneg (z 0)]

end
end CellsProofs.Chemistry.BindingMultiplicity

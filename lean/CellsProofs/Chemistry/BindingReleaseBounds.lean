import CellsProofs.Chemistry.BindingDirections

/-! # Bounding free ligand when release forms share one binder

All concentrations are numerical values in mM. With a signed target t the
unknown excess is x = free − max(t,0), and d = |t|. Every excess is funded
by the same remaining concentration M. The bounds use arithmetic on the
inputs and do not use a Newton iterate or evaluate a square root. -/

namespace CellsProofs.Chemistry.BindingReleaseBounds

open BindingEnsemble BindingEquilibrium BindingDirections
noncomputable section

variable {L : Type*} [Fintype L]

/-- c is binder left in the base form. k is the release coefficient
relative to that form in the 1 mM concentration frame. -/
structure Balance (d k : L → ℝ) (M c : ℝ) (x : L → ℝ) : Prop where
  gap : ∀ i, 0 < d i
  weight : ∀ i, 0 < k i
  base : 0 < c
  excess : ∀ i, 0 ≤ x i
  budget : c + ∑ i, x i = M
  quadratic : ∀ i, x i * (d i + x i) = c * k i

variable {d k x : L → ℝ} {M c : ℝ}

/-- Every excess is bounded by the same available pool. -/
theorem pool_bound (b : Balance d k M c x) (j : L) : x j ≤ M := by
  rw [← b.budget]
  exact (Finset.single_le_sum (fun i _ => b.excess i) (Finset.mem_univ j)).trans
    (le_add_of_nonneg_left b.base.le)

/-- If v bounds the excess from above, its ratio bounds x/c from below.
The denominator uses the opposite end w of the interval for every ligand. -/
def endpoint (d k : L → ℝ) (M : ℝ) (v w : L → ℝ) (j : L) : ℝ :=
  M / (1 + ∑ i, k i / (d i + w i)) * (k j / (d j + v j))

private theorem denom_pos (b : Balance d k M c x) {v : L → ℝ} (hv : ∀ i, 0 ≤ v i) :
    0 < 1 + ∑ i, k i / (d i + v i) :=
  add_pos_of_pos_of_nonneg one_pos <| Finset.sum_nonneg fun i _ =>
    (div_pos (b.weight i) (add_pos_of_pos_of_nonneg (b.gap i) (hv i))).le

/-- One refinement, valid for any enclosing nonnegative interval. -/
theorem refine_bounds (b : Balance d k M c x) {lo hi : L → ℝ}
    (hl : ∀ i, 0 ≤ lo i) (hlx : ∀ i, lo i ≤ x i) (hxh : ∀ i, x i ≤ hi i) :
    ∀ j, endpoint d k M hi lo j ≤ x j ∧ x j ≤ endpoint d k M lo hi j := by
  have hx (i : L) : x i = c * (k i / (d i + x i)) := by
    rw [← mul_div_assoc]
    exact (eq_div_iff (add_pos_of_pos_of_nonneg (b.gap i) (b.excess i)).ne').2
      (b.quadratic i)
  have h₁ (i : L) : k i / (d i + hi i) ≤ k i / (d i + x i) :=
    div_le_div_of_nonneg_left (b.weight i).le
      (add_pos_of_pos_of_nonneg (b.gap i) (b.excess i)) (add_le_add le_rfl (hxh i))
  have h₂ (i : L) : k i / (d i + x i) ≤ k i / (d i + lo i) :=
    div_le_div_of_nonneg_left (b.weight i).le
      (add_pos_of_pos_of_nonneg (b.gap i) (hl i)) (add_le_add le_rfl (hlx i))
  have budget : M = c * (1 + ∑ i, k i / (d i + x i)) := by
    rw [← b.budget, mul_add, mul_one, Finset.mul_sum]
    exact congrArg (c + ·) (Finset.sum_congr rfl fun i _ => hx i)
  have lc : M / (1 + ∑ i, k i / (d i + lo i)) ≤ c := by
    rw [div_le_iff₀ (denom_pos b hl), budget]
    exact mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (Finset.sum_le_sum fun i _ => h₂ i)) b.base.le
  have hh (i : L) := (b.excess i).trans (hxh i)
  have hc : c ≤ M / (1 + ∑ i, k i / (d i + hi i)) := by
    rw [le_div_iff₀ (denom_pos b hh), budget]
    exact mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (Finset.sum_le_sum fun i _ => h₁ i)) b.base.le
  intro j
  rw [hx j]
  constructor
  · exact mul_le_mul lc (h₁ j)
      (div_pos (b.weight j) (add_pos_of_pos_of_nonneg (b.gap j) (hh j))).le b.base.le
  · exact mul_le_mul hc (h₂ j)
      (div_pos (b.weight j) (add_pos_of_pos_of_nonneg (b.gap j) (b.excess j))).le
      (b.base.le.trans hc)

/-- With no prior estimate, two refinements use just d, k and M. -/
theorem twice (b : Balance d k M c x) (j : L) :
    let l := endpoint d k M (fun _ => M) (fun _ => 0)
    let h := endpoint d k M (fun _ => 0) (fun _ => M)
    endpoint d k M h l j ≤ x j ∧ x j ≤ endpoint d k M l h j := by
  have hM : 0 ≤ M := (b.excess j).trans (pool_bound b j)
  have first := refine_bounds b (fun _ => le_rfl) b.excess (pool_bound b)
  exact refine_bounds b (fun i => mul_nonneg
    (div_nonneg hM (denom_pos b (fun _ => le_rfl)).le)
    (div_nonneg (b.weight i).le (add_pos_of_pos_of_nonneg (b.gap i) hM).le))
    (fun i => (first i).1) (fun i => (first i).2) j

private theorem surplus_nonneg {f t p : ℝ} (hf : 0 < f) (hp : 0 < p)
    (hq : f * (f - t) = p) : 0 ≤ f - max t 0 := by
  have h : 0 < f - t := (mul_pos_iff_of_pos_left hf).mp (hq.symm ▸ hp)
  exact sub_nonneg.mpr (max_le (sub_pos.mp h).le hf.le)

private theorem split_target (t : ℝ) : min t 0 + max t 0 = t := by
  rcases le_total t 0 with ht | ht <;> simp [min_eq_left, min_eq_right, max_eq_left,
    max_eq_right, ht]

private theorem product (f t : ℝ) :
    (f - max t 0) * (|t| + (f - max t 0)) = f * (f - t) := by
  rcases le_total t 0 with ht | ht
  · rw [abs_of_nonpos ht, max_eq_right ht]
    ring
  · rw [abs_of_nonneg ht, max_eq_left ht]
    ring

/-- At a positive solution subtract the positive part of each target.
This yields a joint budget even if the targets have different signs.
Targets must be nonzero to initialize the rational bound at zero. -/
theorem of_equilibrium [DecidableEq L] {b : ℝ} (hb : 0 < b)
    (a : Option L → ℝ) (u t : L → ℝ) (ht : ∀ i, t i ≠ 0)
    (heq : total (fun _ : Unit => b) (fun _ => a) (fun _ => release) u = t) :
    Balance (fun i => |t i|) (fun i => Real.exp (a (some i) - a none))
      (b + ∑ i, min (t i) 0)
      (b * fraction (fun z => logWeight (a z) (release z) u) none)
      (fun i => Real.exp (u i) - max (t i) 0) := by
  let w := fun z => logWeight (a z) (release z) u
  have hsum : 0 < ∑ z, Real.exp (w z) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨none, Finset.mem_univ _⟩
  have hc : 0 < b * fraction w none := mul_pos hb (div_pos (Real.exp_pos _) hsum)
  have q (i : L) : Real.exp (u i) * (Real.exp (u i) - t i) =
      b * fraction w none * Real.exp (a (some i) - a none) := by
    rw [← heq]
    exact one_binder_balance b a u i
  refine ⟨fun i => abs_pos.mpr (ht i), fun _ => Real.exp_pos _, hc,
    fun i => surplus_nonneg (Real.exp_pos _) (mul_pos hc (Real.exp_pos _)) (q i), ?_, ?_⟩
  · have budget := remaining_inventory (fun _ : Unit => b) (fun _ => a) u
    simp only [heq, Fintype.sum_unique] at budget
    have parts : (∑ i, min (t i) 0) + ∑ i, max (t i) 0 = ∑ i, t i := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => split_target (t i)
    rw [Finset.sum_sub_distrib]
    linarith only [budget, parts]
  · intro i
    rw [product]
    exact q i

/-- The signed fixture has a single unit of binder, all release coefficients
equal to one and one binary64 step of room above its joint boundary. -/
def targets (i : Fin 3) : ℝ :=
  if i.val = 2 then -7 / 8 + 1 / 2 ^ 53 else -1 / 16

def held (u : Fin 3 → ℝ) : Fin 3 → ℝ :=
  total (fun _ : Unit => 1) (fun _ _ => 0) (fun _ => release) u

private theorem targets_neg (i : Fin 3) : targets i < 0 := by
  unfold targets
  split <;> norm_num

private theorem available : 1 + ∑ i, min (targets i) 0 = (1 : ℝ) / 2 ^ 53 := by
  simp only [fun i => min_eq_left (targets_neg i).le]
  norm_num [Fin.sum_univ_succ, targets]

theorem fixture_unique : ∃! u, held u = targets := by
  refine (exclusive_iff (fun _ : Unit => 1) (fun _ => zero_le_one)
    (by simp) (fun _ _ => 0) targets).2 ?_
  simp only [Fintype.sum_unique]
  rw [add_comm, available]
  norm_num

/-- The endpoints are the exact midpoints between consecutive multiples
of 2⁻¹⁰⁷ around 8441893862184025 · 2⁻¹⁰⁷ mM. -/
theorem fixture_interval (u : Fin 3 → ℝ) (heq : held u = targets) :
    (16883787724368049 : ℝ) / 2 ^ 108 < Real.exp (u 0) ∧
    Real.exp (u 0) < 16883787724368051 / 2 ^ 108 := by
  have bal := of_equilibrium zero_lt_one (fun _ => 0) u targets
    (fun i => (targets_neg i).ne) heq
  rw [available] at bal
  simp only [sub_self, Real.exp_zero, fun i => max_eq_right (targets_neg i).le,
    sub_zero, fun i => abs_of_neg (targets_neg i)] at bal
  obtain ⟨lo, hi⟩ := twice bal 0
  refine ⟨lt_of_lt_of_le ?_ lo, lt_of_le_of_lt hi ?_⟩ <;>
    norm_num [endpoint, Fin.sum_univ_succ, targets]

end

end CellsProofs.Chemistry.BindingReleaseBounds

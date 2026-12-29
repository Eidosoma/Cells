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

section Projection

open BindingFeasibility BindingResponse

variable {I B : Type*} [Fintype I] [Nonempty I]
  {F : B → Type*} [Fintype B] [∀ b, Fintype (F b)] [∀ b, Nonempty (F b)]

/-- Project each form before taking the mean. The contribution of every
form attaining the minimum is exactly zero. -/
def slack (w : I → ℝ) (n : I → L → ℤ) (v : L → ℝ) : ℝ :=
  mean w (fun i => (∑ j, (n i j : ℝ) * v j) - formFloor n v)

theorem slack_nonneg (w : I → ℝ) (n : I → L → ℤ) (v : L → ℝ) :
    0 ≤ slack w n v := by
  have pos : 0 < ∑ i, Real.exp (w i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  refine Finset.sum_nonneg fun i _ => mul_nonneg
    (div_nonneg (Real.exp_pos _).le pos.le) (sub_nonneg.mpr ?_)
  exact Finset.inf'_le (fun z => ∑ j, (n z j : ℝ) * v j) (Finset.mem_univ i)

private theorem slack_eq (w : I → ℝ) (n : I → L → ℤ) (v : L → ℝ) :
    slack w n v = (∑ j, mean w (fun i => (n i j : ℝ)) * v j) - formFloor n v := by
  have pos : 0 < ∑ i, Real.exp (w i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have norm : ∑ i, fraction w i = 1 := by
    simp only [fraction, ← Finset.sum_div, div_self pos.ne']
  simp only [slack, mean, mul_sub, Finset.sum_sub_distrib]
  rw [← Finset.sum_mul, norm, one_mul]
  simp only [Finset.mul_sum, Finset.sum_mul, mul_assoc]
  exact congrArg (· - formFloor n v) Finset.sum_comm

/-- A residual can be evaluated directly in a limiting direction, even
when no single form attains the minima of all coordinates. This identity
holds at an arbitrary trial u, before convergence. -/
theorem projected_balance (T : B → ℝ) (a : (b : B) → F b → ℝ)
    (n : (b : B) → F b → L → ℤ) (u t v : L → ℝ) :
    (∑ j, Real.exp (u j) * v j) +
      ∑ b, T b * slack (fun i => logWeight (a b i) (n b i) u) (n b) v =
    margin T n t v + ∑ j, (total T a n u j - t j) * v j := by
  simp_rw [slack_eq]
  simp only [margin, total, mul_sub, sub_mul, add_mul, Finset.sum_sub_distrib,
    Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm (s := (Finset.univ : Finset B)) (t := (Finset.univ : Finset L))]
  ring

/-- For nonnegative v, the projected free concentration alone gives a
necessary test at any chosen relative tolerance on the directional balance.
It need not suffice to check just this inequality. -/
theorem projected_limit (T : B → ℝ) (hT : ∀ b, 0 ≤ T b)
    (a : (b : B) → F b → ℝ) (n : (b : B) → F b → L → ℤ) (u t v : L → ℝ)
    {ε : ℝ} (h : |∑ j, (total T a n u j - t j) * v j| ≤ ε * margin T n t v) :
    ∑ j, Real.exp (u j) * v j ≤ (1 + ε) * margin T n t v := by
  have pos := Finset.sum_nonneg (s := Finset.univ) fun b _ =>
    mul_nonneg (hT b) (slack_nonneg (fun i => logWeight (a b i) (n b i) u) (n b) v)
  rw [add_mul, one_mul]
  exact (le_add_of_nonneg_right pos).trans <|
    (projected_balance T a n u t v).trans_le (add_le_add le_rfl ((le_abs_self _).trans h))

end Projection

section Trials

/-! An a posteriori check for a single binder. A candidate excess y gives
one estimate of the base concentration from the budget and one from each
ligand. If all estimates lie in a short positive interval, the interval
certifies the accuracy of every component. No iterate or bisection history
enters the test. -/

variable {y : L → ℝ} {lo hi : ℝ}

private theorem excess_order {u v g : ℝ} (hg : 0 < g) (hu : 0 ≤ u) (hv : 0 ≤ v)
    (h : u * (g + u) ≤ v * (g + v)) : u ≤ v := by
  by_contra! h'
  exact (not_lt_of_ge h) <| (mul_le_mul_of_nonneg_left (add_le_add le_rfl h'.le) hv).trans_lt
    (mul_lt_mul_of_pos_right h' (add_pos_of_pos_of_nonneg hg hu))

/-- If the budget estimate M − Σ y and all the estimates yᵢ(dᵢ+yᵢ)/kᵢ
lie between lo and hi, then so does the exact base concentration. -/
theorem trial_base_interval (b : Balance d k M c x) (hy : ∀ i, 0 ≤ y i)
    (pool : M - ∑ i, y i ∈ Set.Icc lo hi)
    (forms : ∀ i, y i * (d i + y i) / k i ∈ Set.Icc lo hi) :
    c ∈ Set.Icc lo hi := by
  constructor
  · by_contra! h
    have hsum : (∑ i, x i) ≤ ∑ i, y i := by
      refine Finset.sum_le_sum fun i _ => excess_order (b.gap i) (b.excess i) (hy i) ?_
      rw [b.quadratic]
      exact (le_div_iff₀ (b.weight i)).mp (h.le.trans (forms i).1)
    linarith only [pool.1, b.budget, h, hsum]
  · by_contra! h
    have hsum : (∑ i, y i) ≤ ∑ i, x i := by
      refine Finset.sum_le_sum fun i _ => excess_order (b.gap i) (hy i) (b.excess i) ?_
      rw [b.quadratic]
      exact (div_le_iff₀ (b.weight i)).mp ((forms i).2.trans h.le)
    linarith only [pool.2, b.budget, h, hsum]

private theorem compare_excess {u v g w : ℝ} (hw : 0 < w)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hlo : 0 < lo) (h : lo ≤ hi)
    (lower : lo ≤ u * (g + u) / w) (upper : v * (g + v) / w ≤ hi) :
    lo * v ≤ hi * u := by
  rcases le_total v u with le | le
  · exact mul_le_mul h le hv (hlo.le.trans h)
  have l : lo * w ≤ u * (g + v) := ((le_div_iff₀ hw).mp lower).trans
    (mul_le_mul_of_nonneg_left (add_le_add le_rfl le) hu)
  apply le_of_mul_le_mul_right _ hw
  linarith only [mul_le_mul_of_nonneg_right l hv,
    mul_le_mul_of_nonneg_right ((div_le_iff₀ hw).mp upper) hu]

/-- Sufficient test. A positive interval with hi ≤ (1+ε)lo certifies
relative error at most ε on every excess, even when M is tiny. -/
theorem trial_relative_error (b : Balance d k M c x) (hy : ∀ i, 0 ≤ y i)
    (pool : M - ∑ i, y i ∈ Set.Icc lo hi)
    (forms : ∀ i, y i * (d i + y i) / k i ∈ Set.Icc lo hi)
    {ε : ℝ} (hlo : 0 < lo) (he : 0 ≤ ε) (narrow : hi ≤ (1 + ε) * lo) (j : L) :
    |y j - x j| ≤ ε * x j := by
  have exact_form : x j * (d j + x j) / k j ∈ Set.Icc lo hi := by
    rw [b.quadratic, mul_div_cancel_right₀ _ (b.weight j).ne']
    exact trial_base_interval b hy pool forms
  have h := pool.1.trans pool.2
  rcases le_total (x j) (y j) with hxy | hyx
  · rw [abs_of_nonneg (sub_nonneg.mpr hxy)]
    apply le_of_mul_le_mul_left _ hlo
    linarith only [compare_excess (b.weight j) (b.excess j) (hy j) hlo h
      exact_form.1 (forms j).2, mul_le_mul_of_nonneg_right narrow (b.excess j)]
  · rw [abs_of_nonpos (sub_nonpos.mpr hyx)]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hyx he)
    apply le_of_mul_le_mul_left _ hlo
    linarith only [compare_excess (b.weight j) (hy j) (b.excess j) hlo h
      (forms j).1 exact_form.2, mul_le_mul_of_nonneg_right narrow (hy j)]

/-- A necessary test even when the trial has exactly the right inventory.
A relative error ε on xᵢ perturbs each of the two positive factors of
xᵢ(dᵢ + xᵢ) by at most ε. All resulting intervals must allow the same c. -/
theorem trial_form_bounds (b : Balance d k M c x) {ε : ℝ} (he : ε ∈ Set.Icc (0 : ℝ) 1)
    (close : ∀ i, |y i - x i| ≤ ε * x i) (i : L) :
    y i * (d i + y i) / k i ∈ Set.Icc ((1 - ε)^2 * c) ((1 + ε)^2 * c) := by
  have h := abs_le.mp (close i)
  have hl : (1 - ε) * x i ≤ y i := by linarith only [h.1]
  have hu : y i ≤ (1 + ε) * x i := by linarith only [h.2]
  have hy := (mul_nonneg (sub_nonneg.mpr he.2) (b.excess i)).trans hl
  have he' := mul_nonneg he.1 (b.gap i).le
  constructor
  · rw [le_div_iff₀ (b.weight i), mul_assoc, ← b.quadratic, sq, mul_mul_mul_comm]
    exact mul_le_mul hl (by linarith only [hl, he'])
      (mul_nonneg (sub_nonneg.mpr he.2) (add_nonneg (b.gap i).le (b.excess i))) hy
  · rw [div_le_iff₀ (b.weight i), mul_assoc, ← b.quadratic, sq, mul_mul_mul_comm]
    exact mul_le_mul hu (by linarith only [hu, he'])
      (add_nonneg (b.gap i).le hy) (hy.trans hu)

/-- For negative targets, B is total binder, and the excess is the free
concentration. Recompute the base fraction from that free vector. -/
def inventory (B : ℝ) (k y : L → ℝ) : ℝ :=
  B / (1 + ∑ i, k i / y i) + ∑ i, y i

private theorem inventory_scale {B α β : ℝ} (hB : 0 ≤ B)
    (hk : ∀ i, 0 < k i) (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i)
    (h : α ≤ β) (xy : ∀ i, α * x i ≤ β * y i) :
    α * inventory B k x ≤ β * inventory B k y := by
  have pos (z : L → ℝ) (hz : ∀ i, 0 < z i) : 0 < 1 + ∑ i, k i / z i :=
    add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg fun i _ =>
      (div_pos (hk i) (hz i)).le)
  unfold inventory
  rw [mul_add, mul_add]
  apply add_le_add
  · have aux : α * (1 + ∑ i, k i / y i) ≤ β * (1 + ∑ i, k i / x i) := by
      rw [mul_add, mul_add, mul_one, mul_one, Finset.mul_sum, Finset.mul_sum]
      refine add_le_add h (Finset.sum_le_sum fun i _ => ?_)
      rw [← mul_div_assoc, ← mul_div_assoc, div_le_div_iff₀ (hy i) (hx i)]
      simpa only [mul_right_comm α (k i) (x i), mul_right_comm β (k i) (y i)] using
        mul_le_mul_of_nonneg_right (xy i) (hk i).le
    rw [← mul_div_assoc, ← mul_div_assoc, div_le_div_iff₀ (pos x hx) (pos y hy)]
    linarith only [mul_le_mul_of_nonneg_right aux hB]
  · rw [Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => xy i

/-- Necessary test. If each free concentration is correct to relative
error ε, the base plus the free concentrations must also match the pool
to relative error ε. For all-negative targets B = M + Σ |Hᵢ|. -/
theorem trial_inventory (b : Balance d k M c x) (hy : ∀ i, 0 < y i)
    {ε : ℝ} (he : 0 ≤ ε) (close : ∀ i, |y i - x i| ≤ ε * x i) :
    |inventory (M + ∑ i, d i) k y - M| ≤ ε * M := by
  have hx (i : L) : 0 < x i := by
    have pos := mul_pos b.base (b.weight i)
    rw [← b.quadratic] at pos
    exact (mul_pos_iff_of_pos_right (add_pos_of_pos_of_nonneg (b.gap i) (b.excess i))).mp pos
  have hB : 0 ≤ M + ∑ i, d i := by
    rw [← b.budget]
    exact add_nonneg (add_nonneg b.base.le (Finset.sum_nonneg fun i _ => b.excess i))
      (Finset.sum_nonneg fun i _ => (b.gap i).le)
  have correct : inventory (M + ∑ i, d i) k x = M := by
    have baseeq : (M + ∑ i, d i) / (1 + ∑ i, k i / x i) = c := by
      apply (div_eq_iff (add_pos_of_pos_of_nonneg one_pos
        (Finset.sum_nonneg fun i _ => (div_pos (b.weight i) (hx i)).le)).ne').mpr
      have term (i : L) : c * (k i / x i) = d i + x i := by
        rw [← mul_div_assoc, ← b.quadratic, mul_div_cancel_left₀ _ (hx i).ne']
      rw [← b.budget, mul_add, mul_one, Finset.mul_sum]
      simp_rw [term, Finset.sum_add_distrib]
      ring
    rw [inventory, baseeq, b.budget]
  have upper := inventory_scale hB b.weight hy hx (show (1 : ℝ) ≤ 1 + ε by linarith)
    (fun i => by linarith only [(abs_le.mp (close i)).2])
  have lower := inventory_scale hB b.weight hx hy (show 1 - ε ≤ 1 by linarith)
    (fun i => by linarith only [(abs_le.mp (close i)).1])
  rw [correct] at upper lower
  exact abs_le.mpr ⟨by linarith only [lower], by linarith only [upper]⟩

end Trials

end

end CellsProofs.Chemistry.BindingReleaseBounds

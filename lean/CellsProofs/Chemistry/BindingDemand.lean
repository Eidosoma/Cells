import CellsProofs.Chemistry.BindingScale

/-! # Choosing a common direction from signed binder totals

One binder has a base form and one exclusive release per ligand. When
each ligand total is nonpositive, its free concentration cannot exceed
the corresponding release. At equilibrium this controls cancellation
in the free part even if the replaced ligand has little of that part.
Concentrations use mM. The coordinate vector and probabilities are
dimensionless. -/

namespace CellsProofs.Chemistry.BindingDemand

open BindingEnsemble BindingEquilibrium BindingScale
open scoped Matrix

noncomputable section

variable {I : Type*} [Fintype I] {x : I → ℝ} {T : ℝ} {k : I → ℕ}

private theorem prob (a : Option I → ℝ) (f : Option I) : 0 ≤ fraction a f :=
  div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)

private theorem norm (a : Option I → ℝ) : ∑ f, fraction a f = 1 := by
  have pos : 0 < ∑ f, Real.exp (a f) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨none, Finset.mem_univ _⟩
  simp only [fraction, ← Finset.sum_div, div_self pos.ne']

private theorem unsplit (hx : ∀ i, 0 ≤ x i) (v b : I → ℝ) :
    mass x b ≤ 2 * (mass x (fun i => v i + b i) + mass x v) := by
  simp only [mass, ← Finset.sum_add_distrib, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have h : ((v i + b i) + -v i)^2 ≤ 2 * ((v i + b i)^2 + (-v i)^2) := add_sq_le
  rw [add_right_comm, add_neg_cancel, zero_add, neg_sq] at h
  linarith only [mul_le_mul_of_nonneg_left h (hx i)]

/-- The retained free terms are covered by the release second moment.
The base contribution to that moment can only increase the bound. -/
theorem covered (hT : 0 ≤ T) (a : Option I → ℝ)
    (hx : ∀ i, x i ≤ T * fraction a (some i) * (k i : ℝ)^2)
    (v : I → ℝ) (M t : ℝ) :
    mass x v ≤ T * mass (fraction a) (offset k v M t) := by
  unfold mass
  rw [Fintype.sum_option, mul_add, Finset.mul_sum]
  apply le_add_of_nonneg_of_le (mul_nonneg hT (mul_nonneg (prob _ _) (sq_nonneg _)))
  apply Finset.sum_le_sum
  intro i _
  simp only [offset, mul_pow, neg_sq, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right (hx i) (sq_nonneg _)

variable [DecidableEq I]

/-- This sufficient condition can also be checked at a trial iterate.
Only the lower bound on the release probability uses the selected index. -/
theorem lower (hx : ∀ i, 0 ≤ x i) (hT : 0 ≤ T) (a : Option I → ℝ)
    (cap : ∀ i, x i ≤ T * fraction a (some i) * (k i : ℝ)^2)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} {q : ℝ} (hq : 0 ≤ q) (lt : q < 1) (share : q ≤ fraction a (some j))
    (v : I → ℝ) (hv : v j = 0) (t : ℝ) :
    let d := fun i => v i + w i * t
    q * scale x T a k v w M t ≤ 4 * dotProduct d (hessian x T a k *ᵥ d) := by
  dsimp only
  rw [exclusive x T a k v w M t common]
  let b := fun i => w i * t
  let g := offset k v M t
  let F := mass x (fun i => v i + b i)
  have pos : 0 ≤ F := Finset.sum_nonneg fun i _ => mul_nonneg (hx i) (sq_nonneg _)
  have h : scale x T a k v w M t ≤ 2 * F + 4 * (T * mass (fraction a) g) := by
    unfold scale F g b
    linarith only [unsplit hx v (fun i => w i * t), covered hT a cap v M t]
  have variance := variance_lower (h := g) (prob a) (norm a) (by simp [g, offset, hv])
    lt share
  have h1 := mul_le_mul_of_nonneg_left h hq
  have h2 := mul_le_mul_of_nonneg_left variance hT
  have h3 : q * F ≤ F := mul_le_of_le_one_left pos lt.le
  unfold F g b at *
  linarith only [h1, h2, h3, pos]

/-- At equilibrium the released equivalents equal the free amount
minus the signed total of that ligand, in the common mM frame. -/
def balance (k : I → ℕ) (x t : I → ℝ) (T : ℝ) (a : Option I → ℝ) : Prop :=
  ∀ i, x i - t i = T * fraction a (some i) * (k i : ℝ)

variable {t : I → ℝ} {a : Option I → ℝ}

theorem of_equilibrium (beta : Option I → ℝ) (u : I → ℝ)
    (hu : total (fun _ : Unit => T) (fun _ => beta)
      (fun _ => BindingMultiplicity.counts k) u = t) :
    balance k (fun i => Real.exp (u i)) t T
      (fun f => logWeight (beta f) (BindingMultiplicity.counts k f) u) := by
  intro i
  rw [← hu]
  simp [total, BindingResponse.mean, BindingMultiplicity.counts, mul_ite]
  ring

/-- The fraction of all binder molecules needed just to cover one deficit. -/
def demand (k : I → ℕ) (t : I → ℝ) (T : ℝ) (i : I) : ℝ :=
  -t i / (T * k i)

omit [DecidableEq I] in
theorem release_share (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (eq : balance k x t T a) (j : I) : demand k t T j < fraction a (some j) := by
  have den := mul_pos hT (Nat.cast_pos.mpr (hk j) : 0 < (k j : ℝ))
  apply (div_lt_iff₀ den).mpr
  linarith only [eq j, hx j]

omit [DecidableEq I] in
theorem cap (hk : ∀ i, 0 < k i) (ht : ∀ i, t i ≤ 0) (hT : 0 ≤ T)
    (eq : balance k x t T a) (i : I) :
    x i ≤ T * fraction a (some i) * (k i : ℝ)^2 := by
  calc
    _ ≤ x i - t i := (le_sub_self_iff _).mpr (ht i)
    _ = _ := eq i
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (le_self_pow₀ (by exact_mod_cast hk i : (1 : ℝ) ≤ k i) (by decide))
      (mul_nonneg hT (prob a _))

/-- Pick j using the totals alone. Any free concentration share
is allowed when all signed targets are nonpositive. -/
theorem from_totals (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (ht : ∀ i, t i ≤ 0) (eq : balance k x t T a)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M) (j : I) (z : I → ℝ) :
    let D := mass (coeff x T a k w M j) z
    let Q := dotProduct z (BindingPivot.inBasis (hessian x T a k) w j *ᵥ z)
    demand k t T j * D ≤ 4 * Q ∧ Q ≤ 2 * D := by
  have nonneg (i) := (hx i).le
  have frac := release_share hx hT hk eq j
  have lt := frac.trans_le (show fraction a (some j) ≤ 1 by
    simpa only [norm] using
      (Finset.single_le_sum (f := fraction a) (fun i _ => prob a i) (Finset.mem_univ (some j))))
  have q : 0 ≤ demand k t T j :=
    div_nonneg (neg_nonneg.mpr (ht j)) (mul_nonneg hT.le (Nat.cast_nonneg _))
  dsimp only
  rw [← scale_eq]
  constructor
  · rw [BindingPivot.inBasis, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose, ← Matrix.mulVec_mulVec, move]
    exact lower nonneg hT.le a (cap hk ht hT.le eq) w M common q lt frac.le
      (retained z j) (by simp [retained]) (z j)
  · have high := (BindingScale.inBasis nonneg hT.le a k w M common
      (j := j) (γ := 0) zero_lt_one (prob _ _) (by
        rw [zero_mul, zero_mul]
        exact mul_nonneg (nonneg j) (sq_nonneg _)) z).2
    simpa only [sub_zero] using high

omit [DecidableEq I] in
theorem choose [Nonempty I] (k : I → ℕ) (t : I → ℝ) (T : ℝ) :
    ∃ j, ∀ i, demand k t T i ≤ demand k t T j := by
  obtain ⟨j, _, best⟩ := Finset.univ.exists_max_image (demand k t T) Finset.univ_nonempty
  exact ⟨j, fun i => best i (Finset.mem_univ i)⟩

private theorem coeff_nonneg (hx : ∀ i, 0 < x i) (hT : 0 < T)
    (a : Option I → ℝ) (k : I → ℕ) (w : I → ℝ) (M : ℝ) (j i : I) :
    0 ≤ coeff x T a k w M j i := by
  unfold coeff
  split
  · exact add_nonneg (Finset.sum_nonneg fun l _ => mul_nonneg (hx l).le (sq_nonneg _))
      (mul_nonneg (mul_nonneg hT.le (prob a _)) (sq_nonneg _))
  · exact add_nonneg (hx i).le (mul_nonneg (mul_nonneg hT.le (prob a _)) (sq_nonneg _))

/-- For a largest demand, the lower bound uses only the sum of all
demands and the number of ligands. Ties may be resolved either way. -/
theorem largest (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (ht : ∀ i, t i ≤ 0) (eq : balance k x t T a)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} (best : ∀ i, demand k t T i ≤ demand k t T j) (z : I → ℝ) :
    let D := mass (coeff x T a k w M j) z
    let Q := dotProduct z (BindingPivot.inBasis (hessian x T a k) w j *ᵥ z)
    (∑ i, demand k t T i) * D ≤ 4 * Fintype.card I * Q := by
  intro D Q
  have nonneg : 0 ≤ D :=
    Finset.sum_nonneg fun i _ => mul_nonneg (coeff_nonneg hx hT a k w M j i) (sq_nonneg _)
  have h := Finset.sum_le_card_nsmul Finset.univ (demand k t T) _
    (fun i _ => best i)
  rw [Finset.card_univ, nsmul_eq_mul] at h
  calc
    _ ≤ (Fintype.card I * demand k t T j) * D := mul_le_mul_of_nonneg_right h nonneg
    _ = Fintype.card I * (demand k t T j * D) := mul_assoc _ _ _
    _ ≤ (Fintype.card I : ℝ) * (4 * Q) := mul_le_mul_of_nonneg_left
      (from_totals hx hT hk ht eq w M common j z).1 (Nat.cast_nonneg _)
    _ = _ := by ring

/-- Scaled entry errors give an error bound in every direction. The
error allowance is a hypothesis on the computed entries. -/
theorem relative (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (ht : ∀ i, t i ≤ 0) (eq : balance k x t T a)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} {q : ℝ} (pos : 0 < q) (req : q ≤ demand k t T j)
    {ε : ℝ} (hε : 0 ≤ ε) (A : Matrix I I ℝ) (z : I → ℝ) :
    let D := coeff x T a k w M j
    let R := BindingPivot.inBasis (hessian x T a k) w j
    (∀ i l, (A i l - R i l)^2 ≤ ε^2 * D i * D l) →
    |dotProduct z (A *ᵥ z) - dotProduct z (R *ᵥ z)| ≤
      (4 * Fintype.card I * ε / q) * dotProduct z (R *ᵥ z) := by
  intro D R h
  have hd := coeff_nonneg hx hT a k w M j
  have scale_pos : 0 ≤ mass D z :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hd i) (sq_nonneg _)
  have bound := (mul_le_mul_of_nonneg_right req scale_pos).trans
    (from_totals hx hT hk ht eq w M common j z).1
  apply (entry_error hd hε h z).trans
  calc
    _ = ((Fintype.card I : ℝ) * ε / q) * (q * mass D z) := by
      unfold D
      field_simp
      ring
    _ ≤ ((Fintype.card I : ℝ) * ε / q) * (4 * dotProduct z (R *ᵥ z)) :=
      mul_le_mul_of_nonneg_left bound (by positivity)
    _ = _ := by ring

omit [DecidableEq I] in
/-- At equilibrium the spare binder inventory is split between the base
and the free ligands, with each free term divided by its release count. -/
theorem spare (hk : ∀ i, 0 < k i) (eq : balance k x t T a) :
    T + BindingMultiplicity.pool k t =
      T * fraction a none + BindingMultiplicity.pool k x := by
  have scaled (i) : x i / k i - t i / k i = T * fraction a (some i) := by
    rw [← sub_div, eq i, mul_div_cancel_right₀ _ (Nat.cast_ne_zero.mpr (hk i).ne')]
  have s := Finset.sum_congr (s₁ := Finset.univ) rfl (fun i _ => scaled i)
  have h := norm a
  rw [Fintype.sum_option] at h
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at s
  unfold BindingMultiplicity.pool
  linarith only [s, congrArg (T * ·) h]

/-- Conservative diagonal weights, in mM, using only the totals and
counts. K bounds the counts from above. -/
def budget (k : I → ℕ) (t : I → ℝ) (T M K : ℝ) (j i : I) : ℝ :=
  if i = j then M^2 * (T + BindingMultiplicity.pool k t) / K else -t i * k i

theorem budget_le (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (ht : ∀ i, t i ≤ 0) (eq : balance k x t T a)
    {K : ℝ} (maxCount : ∀ i, (k i : ℝ) ≤ K)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M) (j i : I) :
    0 ≤ budget k t T M K j i ∧ budget k t T M K j i ≤ coeff x T a k w M j i := by
  have one : 1 ≤ K := le_trans (by exact_mod_cast hk j : (1 : ℝ) ≤ k j) (maxCount j)
  have kp : 0 < K := lt_of_lt_of_le zero_lt_one one
  have base := mul_nonneg hT.le (prob a none)
  unfold budget coeff
  by_cases pivot : i = j
  · rw [if_pos pivot, if_pos pivot, spare hk eq]
    have ps : 0 ≤ BindingMultiplicity.pool k x :=
      Finset.sum_nonneg fun r _ => div_nonneg (hx r).le (Nat.cast_nonneg _)
    refine ⟨by positivity, (div_le_iff₀ kp).mpr ?_⟩
    have free : M^2 * BindingMultiplicity.pool k x ≤ mass x w * K := by
      rw [BindingMultiplicity.pool, mass, Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_le_sum
      intro r _
      calc
        _ = x r * w r ^ 2 * k r := by
          rw [← common r]
          have nz : (k r : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hk r).ne'
          field_simp
          ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (maxCount r) (by have := hx r; positivity)
    have b := le_mul_of_one_le_right (mul_nonneg base (sq_nonneg M)) one
    linarith only [free, b]
  · rw [if_neg pivot, if_neg pivot]
    refine ⟨mul_nonneg (neg_nonneg.mpr (ht i)) (Nat.cast_nonneg _), ?_⟩
    have more := mul_nonneg (hx i).le (Nat.cast_nonneg (α := ℝ) (k i))
    linarith only [congrArg (· * (k i : ℝ)) (eq i), more, hx i]

/-- A test stated entirely with input-based tolerances. It bounds the
quadratic error relative to the response at an exact equilibrium. -/
theorem input_error (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (ht : ∀ i, t i ≤ 0) (eq : balance k x t T a)
    {K : ℝ} (maxCount : ∀ i, (k i : ℝ) ≤ K)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} {q : ℝ} (pos : 0 < q) (req : q ≤ demand k t T j)
    {ε : ℝ} (hε : 0 ≤ ε) (A : Matrix I I ℝ) (z : I → ℝ) :
    let C := budget k t T M K j
    let R := BindingPivot.inBasis (hessian x T a k) w j
    (∀ i l, (A i l - R i l)^2 ≤ ε^2 * C i * C l) →
    |dotProduct z (A *ᵥ z) - dotProduct z (R *ᵥ z)| ≤
      (4 * Fintype.card I * ε / q) * dotProduct z (R *ᵥ z) := by
  intro C R h
  apply relative hx hT hk ht eq w M common pos req hε A z
  have b := budget_le hx hT hk ht eq maxCount w M common j
  intro i l
  exact (h i l).trans
    (mul_le_mul (mul_le_mul_of_nonneg_left (b i).2 (sq_nonneg ε)) (b l).2 (b l).1
      (mul_nonneg (sq_nonneg ε) ((b i).1.trans (b i).2)))

private theorem diag (hT : 0 < T) (a : Option I → ℝ)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M) (j i : I) :
    BindingPivot.inBasis (hessian x T a k) w j i i ≤ coeff x T a k w M j i := by
  unfold coeff
  by_cases pivot : i = j
  · subst i
    rw [if_pos rfl, BindingPivot.replaced, common_response x T a k w M common]
    linarith only [mul_nonneg (mul_nonneg hT.le (sq_nonneg M)) (sq_nonneg (fraction a none))]
  · rw [if_neg pivot, BindingPivot.retained _ _ pivot]
    simp [hessian, BindingResponse.response, BindingResponse.binderResponse,
      BindingResponse.mean, BindingMultiplicity.counts, ite_mul, mul_ite]
    linarith only [mul_nonneg (mul_nonneg hT.le (sq_nonneg (k i : ℝ)))
      (sq_nonneg (fraction a (some i)))]

omit [DecidableEq I] in
private theorem gram {R : Matrix I I ℝ} (hR : R.PosSemidef) (i l : I) :
    0 ≤ R i i ∧ R i l ^ 2 ≤ R i i * R l l := by
  obtain ⟨A, rfl⟩ := Matrix.posSemidef_iff_eq_transpose_mul_self.mp hR
  simp only [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.mul_apply, Matrix.transpose_apply]
  refine ⟨Finset.sum_nonneg fun r _ => mul_self_nonneg _, ?_⟩
  simpa only [sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun r => A r i) (fun r => A r l)

/-- In the transformed coordinates each squared entry is bounded by
the product of its two diagonal scales. -/
theorem entry (hx : ∀ i, 0 < x i) (hT : 0 < T) (a : Option I → ℝ)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M) (j i l : I) :
    let R := BindingPivot.inBasis (hessian x T a k) w j
    let D := coeff x T a k w M j
    (R i l)^2 ≤ D i * D l := by
  have pos : (hessian x T a k).PosDef :=
    BindingResponse.response_posDef x hx _ (fun _ => hT.le) _ _
  have h : (BindingPivot.inBasis (hessian x T a k) w j).PosSemidef := by
    simpa only [BindingPivot.inBasis, Matrix.conjTranspose_eq_transpose_of_trivial,
      Matrix.mul_assoc] using
      pos.posSemidef.conjTranspose_mul_mul_same (BindingPivot.basis w j)
  exact (gram h i l).2.trans (mul_le_mul (diag hT a w M common j i)
    (diag hT a w M common j l) (gram h l l).1 (coeff_nonneg hx hT a k w M j i))

/-- Even if a cross entry is tiny, absolute errors up to ερ are
admissible when every input budget reaches ρ. This is an error model
for a stored matrix, independent of any particular hardware. -/
theorem with_floor (hx : ∀ i, 0 < x i) (hT : 0 < T) (hk : ∀ i, 0 < k i)
    (ht : ∀ i, t i ≤ 0) (eq : balance k x t T a)
    {K : ℝ} (maxCount : ∀ i, (k i : ℝ) ≤ K)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} {q : ℝ} (pos : 0 < q) (req : q ≤ demand k t T j)
    {ρ : ℝ} (hr : 0 ≤ ρ) (floor : ∀ i, ρ ≤ budget k t T M K j i)
    {ε : ℝ} (hε : 0 ≤ ε) (A : Matrix I I ℝ) (z : I → ℝ) :
    let R := BindingPivot.inBasis (hessian x T a k) w j
    (∀ i l, |A i l - R i l| ≤ ε * max ρ |R i l|) →
    |dotProduct z (A *ᵥ z) - dotProduct z (R *ᵥ z)| ≤
      (4 * Fintype.card I * ε / q) * dotProduct z (R *ᵥ z) := by
  intro R h
  apply relative hx hT hk ht eq w M common pos req hε A z
  let D := coeff x T a k w M j
  have le (i) : ρ ≤ D i :=
    (floor i).trans (budget_le hx hT hk ht eq maxCount w M common j i).2
  intro i l
  have bound : (max ρ |R i l|)^2 ≤ D i * D l := by
    rcases le_total ρ |R i l| with small | big
    · rw [max_eq_right small, sq_abs]
      exact entry hx hT a w M common j i l
    · rw [max_eq_left big, sq]
      exact mul_le_mul (le i) (le l) hr (hr.trans (le i))
  have r := pow_le_pow_left₀ (abs_nonneg _) (h i l) 2
  rw [sq_abs, mul_pow] at r
  rw [mul_assoc]
  exact r.trans (mul_le_mul_of_nonneg_left bound (sq_nonneg _))

section Controls

/-- For a 1 mM binder with unit weights, certify both existence and a
relative perturbation bound at the exact solution. A is a proposed
stored response in the new coordinates. Even a zero cross entry has
an absolute allowance in mM. -/
def control (k : Fin 3 → ℕ) (t w : Fin 3 → ℝ) : Prop :=
  (∃! u, BindingMultiplicity.inventory k u = t) ∧
  ∀ u, BindingMultiplicity.inventory k u = t →
    let x := fun i => Real.exp (u i)
    let a := BindingMultiplicity.weights k u
    let R := BindingPivot.inBasis (hessian x 1 a k) w 2
    ∀ A : Matrix (Fin 3) (Fin 3) ℝ,
      (∀ i l, |A i l - R i l| ≤ (1/2^51) * max (1/10^13) |R i l|) →
      ∀ z : Fin 3 → ℝ, z ≠ 0 →
        let Q := dotProduct z (R *ᵥ z)
        let P := dotProduct z (A *ᵥ z)
        0 < P ∧ |P - Q| ≤ 1200 / (49 * 2^51) * Q

private theorem certify (k : Fin 3 → ℕ) (t w : Fin 3 → ℝ)
    (hk : ∀ i, 0 < k i) (ht : ∀ i, t i < 0) (hw : w 2 ≠ 0)
    (common : ∀ i, (k i : ℝ) * w i = (k 2 : ℝ) * w 2)
    (maxCount : ∀ i, (k i : ℝ) ≤ k 2) (positive : 0 < 1 + BindingMultiplicity.pool k t)
    (req : 49/100 ≤ demand k t 1 2)
    (floor : ∀ i, 1/10^13 ≤ budget k t 1 ((k 2 : ℝ) * w 2) (k 2) 2 i) :
    control k t w := by
  refine ⟨(BindingMultiplicity.exists_iff (fun i => Nat.cast_pos.mpr (hk i)) ht).mpr positive, ?_⟩
  intro u hu x a R A err z hz Q P
  have hx (i) : 0 < x i := Real.exp_pos _
  have eq : balance k x t 1 a := of_equilibrium (fun _ => 0) u hu
  have nonpos (i) := (ht i).le
  have one : (0 : ℝ) < 1 := zero_lt_one
  have bound : |P - Q| ≤ 1200 / (49 * 2^51) * Q := by
    have h := with_floor hx one hk nonpos eq maxCount w _ common
      (by norm_num) req (by norm_num) floor (ε := 1/2^51) (by norm_num) A z err
    norm_num [Fintype.card_fin] at h ⊢
    exact h
  have low := (from_totals hx one hk nonpos eq w _ common 2 z).1
  rw [← scale_eq] at low
  have s := scale_pos hx one.le a k hw ((k 2 : ℝ) * w 2) hz
  have pos : 0 < Q := by
    have prod := mul_pos (lt_of_lt_of_le (by norm_num) req) s
    exact pos_of_mul_pos_right (prod.trans_le low) (by norm_num)
  exact ⟨by linarith only [pos, (abs_le.mp bound).1], bound⟩

/-- The upper binary64 neighbor of the zero-margin target in each
of the five count triples from binding_reference.py --rays. -/
theorem controls :
    control ![7, 9, 11] ![-7/4, -9/4, -11/2 + 1/2^50] ![99, 77, 63] ∧
    control ![7, 8, 13] ![-7/4, -8/4, -13/2 + 1/2^50] ![104, 91, 56] ∧
    control ![1, 18, 26] ![-1/4, -18/4, -13 + 1/2^49] ![234, 13, 9] ∧
    control ![7, 10, 11] ![-7/4, -10/4, -11/2 + 1/2^50] ![110, 77, 70] ∧
    control ![7, 9, 13] ![-7/4, -9/4, -13/2 + 1/2^50] ![117, 91, 63] := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  all_goals
    apply certify
    all_goals
      try intro i; fin_cases i
    all_goals norm_num [budget, demand, BindingMultiplicity.pool, Fin.sum_univ_three,
      Matrix.cons_val_two]
    all_goals split <;> norm_num

end Controls

end
end CellsProofs.Chemistry.BindingDemand

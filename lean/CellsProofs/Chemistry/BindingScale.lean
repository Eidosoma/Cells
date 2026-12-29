import CellsProofs.Chemistry.BindingMultiplicity
import CellsProofs.Chemistry.BindingPivot

/-! # A diagonal bound for the response of mutually exclusive releases

Replace one ligand coordinate j by a common direction w with kᵢ wᵢ = M.
The coefficient along w is t. The retained perturbation v has vⱼ = 0.
Two shares give a sufficient lower bound for every direction, including
the weak mode. All sums and inequalities here use exact real arithmetic. -/

namespace CellsProofs.Chemistry.BindingScale

open BindingResponse BindingEnsemble
open scoped Matrix
noncomputable section

variable {I : Type*} [Fintype I]

/-- The weighted sum of squares. For free concentrations x in mM this
is the free part of the quadratic response to a log perturbation v. -/
def mass (x v : I → ℝ) : ℝ := ∑ i, x i * (v i)^2

private theorem mass_nonneg {x : I → ℝ} (hx : ∀ i, 0 ≤ x i) (v : I → ℝ) :
    0 ≤ mass x v := Finset.sum_nonneg fun i _ => mul_nonneg (hx i) (sq_nonneg _)

private theorem at_le_mass {x : I → ℝ} (hx : ∀ i, 0 ≤ x i) (v : I → ℝ) (j : I) :
    x j * (v j)^2 ≤ mass x v :=
  Finset.single_le_sum (f := fun i => x i * (v i)^2)
    (fun i _ => mul_nonneg (hx i) (sq_nonneg _)) (Finset.mem_univ j)

/-- Removing the cross terms of the free part gives a lower bound
after scaling by γ if the replaced ligand carries enough of the response. -/
theorem free_lower {x v b : I → ℝ} {j : I} {γ : ℝ} (hx : ∀ i, 0 ≤ x i)
    (hv : v j = 0) (lt : γ < 1) (share : γ * (2 - γ) * mass x b ≤ x j * (b j)^2) :
    γ * (mass x v + mass x b) ≤ mass x (fun i => v i + b i) := by
  have h := at_le_mass hx (fun i => (1 - γ)*v i + b i) j
  simp only [hv, mul_zero, zero_add] at h
  have eq : (1 - γ) * (mass x (fun i => v i + b i) - γ * (mass x v + mass x b)) =
      mass x (fun i => (1 - γ)*v i + b i) - γ*(2 - γ)*mass x b := by
    unfold mass
    simp only [← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  apply sub_nonneg.mp
  apply nonneg_of_mul_nonneg_right _ (sub_pos.mpr lt)
  rw [eq]
  exact sub_nonneg.mpr (share.trans h)

theorem free_upper {x v b : I → ℝ} {j : I} {γ : ℝ} (hx : ∀ i, 0 ≤ x i)
    (hv : v j = 0) (lt : γ < 1) (share : γ * (2 - γ) * mass x b ≤ x j * (b j)^2) :
    mass x (fun i => v i + b i) ≤ (2 - γ) * (mass x v + mass x b) := by
  have h := free_lower (v := fun i => -v i) hx (by simp [hv]) lt share
  have neg : mass x (fun i => -v i) = mass x v := by simp [mass]
  rw [neg] at h
  have id : mass x (fun i => v i + b i) + mass x (fun i => -v i + b i) =
      2 * (mass x v + mass x b) := by
    unfold mass
    simp only [← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  linarith only [id, h]

/-- The form used as origin has h j = 0. Its probability alone gives
a lower bound on the variance relative to the second moment. -/
theorem variance_lower {p h : I → ℝ} {j : I} {γ : ℝ} (hp : ∀ i, 0 ≤ p i)
    (norm : ∑ i, p i = 1) (hj : h j = 0) (lt : γ < 1) (share : γ ≤ p j) :
    γ * mass p h ≤ mass p h - (∑ i, p i * h i)^2 := by
  let m := ∑ i, p i * h i
  have mid := at_le_mass hp (fun i => (1 - γ)*h i - m) j
  simp only [hj, mul_zero, zero_sub, neg_sq] at mid
  have eq : (1 - γ) * (mass p h - m^2 - γ * mass p h) =
      mass p (fun i => (1 - γ)*h i - m) - γ*m^2 := by
    have term (i : I) : p i * ((1 - γ)*h i - m)^2 =
        (1 - γ)^2 * (p i * h i^2) - 2*(1 - γ)*m*(p i * h i) + p i * m^2 := by ring
    simp only [mass, term, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, norm]
    unfold m
    ring
  apply sub_nonneg.mp
  apply nonneg_of_mul_nonneg_right _ (sub_pos.mpr lt)
  rw [eq]
  exact sub_nonneg.mpr ((mul_le_mul_of_nonneg_right share (sq_nonneg _)).trans mid)

variable {F : Type*} [Fintype F]

private theorem contract_mean (a : F → ℝ) (n : F → I → ℝ) (d : I → ℝ) :
    (∑ i, mean a (fun f => n f i) * d i) = mean a (fun f => dotProduct (n f) d) := by
  simp only [mean, dotProduct, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

/-- Project the existing binder matrix along d. This gives a scalar
variance without assuming exclusivity of the forms. -/
theorem project (T : ℝ) (a : F → ℝ) (n : F → I → ℝ) (d : I → ℝ) :
    let g := fun f => dotProduct (n f) d
    dotProduct d (binderResponse T a n *ᵥ d) =
      T * (mean a (fun f => g f * g f) - mean a g * mean a g) := by
  let g := fun f => dotProduct (n f) d
  have row (i) : (binderResponse T a n *ᵥ d) i =
      T * (mean a (fun f => n f i * g f) - mean a (fun f => n f i) * mean a g) := by
    simp only [Matrix.mulVec, dotProduct, binderResponse, mul_assoc T, ← Finset.mul_sum,
      sub_mul, Finset.sum_sub_distrib, mul_assoc]
    rw [contract_mean a (fun f j => n f i * n f j) d, contract_mean a n d]
    simp only [dotProduct, mul_assoc, ← Finset.mul_sum, g]
  rw [dotProduct_comm]
  change (∑ i, (binderResponse T a n *ᵥ d) i * d i) = _
  simp only [row, mul_assoc T, ← Finset.mul_sum, sub_mul, Finset.sum_sub_distrib]
  have h (i) : mean a (fun f => n f i) * mean a g * d i =
      mean a g * (mean a (fun f => n f i) * d i) := by ring
  simp only [h, ← Finset.mul_sum]
  rw [contract_mean a (fun f i => n f i * g f) d, contract_mean a n d]
  have hx (f) : dotProduct (fun i => n f i * g f) d = g f * g f := by
    calc
      _ = dotProduct (n f) d * g f := by
        simp only [dotProduct, Finset.sum_mul]
        exact Finset.sum_congr rfl fun i _ => by ring
      _ = _ := rfl
  simp only [hx, g]

/-- Change in each log weight after subtracting the common release
shift. The base contributes M t. Each release uses one retained axis. -/
def offset (k : I → ℕ) (v : I → ℝ) (M t : ℝ) : Option I → ℝ
  | none => M*t
  | some i => -(k i : ℝ)*v i

def scale (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ)
    (v w : I → ℝ) (M t : ℝ) : ℝ :=
  mass x v + mass x (fun i => w i * t) + T * mass (fraction a) (offset k v M t)

/-- In the variables t and v with v j = 0 this is a diagonal form. -/
theorem diagonal (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ)
    (v w : I → ℝ) (M t : ℝ) :
    scale x T a k v w M t =
      (mass x w + T * fraction a none * M^2) * t^2 +
        ∑ i, (x i + T * fraction a (some i) * (k i : ℝ)^2) * (v i)^2 := by
  have mul : mass x (fun i => w i * t) = mass x w * t^2 := by
    simp only [mass, mul_pow, mul_assoc, Finset.sum_mul]
  unfold scale
  rw [mul]
  unfold mass
  rw [Fintype.sum_option]
  simp only [offset, mul_pow, neg_sq, mul_add, add_mul, Finset.mul_sum, Finset.sum_add_distrib,
    mul_assoc]
  ring

variable [DecidableEq I]

/-- One binder with a base and one mutually exclusive release per ligand. -/
def hessian (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ) : Matrix I I ℝ :=
  response (Forms := fun _ : Unit => Option I) x (fun _ => T) (fun _ => a)
    (fun _ f i => (BindingMultiplicity.counts k f i : ℝ))

/-- Subtracting the common release shift leaves the response unchanged.
This is the actual response from BindingResponse, in a new direction. -/
theorem exclusive (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ)
    (v w : I → ℝ) (M t : ℝ) (common : ∀ i, (k i : ℝ) * w i = M) :
    let d := fun i => v i + w i * t
    let h := offset k v M t
    dotProduct d (hessian x T a k *ᵥ d) =
      mass x d + T * (mass (fraction a) h - (∑ f, fraction a f * h f)^2) := by
  intro d h
  let n := fun f i => (BindingMultiplicity.counts k f i : ℝ)
  let g := fun f => dotProduct (n f) d
  have shift : (fun f => g f - -(M*t)) = h := by
    funext f
    cases f with
    | none => simp [g, n, BindingMultiplicity.counts, dotProduct, h, offset]
    | some i =>
      simp [g, n, BindingMultiplicity.counts, dotProduct, h, offset, ite_mul, d]
      rw [← common i]
      ring
  have cov := BindingReference.covariance_shift a g g 0 (-(M*t)) (-(M*t))
  simp only [sub_zero] at cov
  have diff : mean a (fun f => g f * g f) - mean a g * mean a g =
      mass (fraction a) h - (∑ f, fraction a f * h f)^2 := by
    rw [← cov, ← shift]
    simp only [mass, mean, pow_two]
  have mat : hessian x T a k = Matrix.diagonal x + binderResponse T a n := by
    simp [hessian, response, n]
  rw [mat, Matrix.add_mulVec, dotProduct_add, project, ← diff]
  congr 1
  simp only [dotProduct, Matrix.mulVec_diagonal, mass]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Two scalar comparisons give one pair of bounds simultaneously in
every direction. They concern the exact response at the current state.
They need no equilibrium hypothesis or eigensolver. -/
theorem bounds {x : I → ℝ} (hx : ∀ i, 0 ≤ x i) {T : ℝ} (hT : 0 ≤ T)
    (a : Option I → ℝ) (k : I → ℕ) (w : I → ℝ) (M : ℝ)
    (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} {γ : ℝ} (lt : γ < 1) (release : γ ≤ fraction a (some j))
    (free : γ * (2 - γ) * mass x w ≤ x j * (w j)^2)
    (v : I → ℝ) (hv : v j = 0) (t : ℝ) :
    let d := fun i => v i + w i * t
    let D := scale x T a k v w M t
    let Q := dotProduct d (hessian x T a k *ᵥ d)
    γ * D ≤ Q ∧ Q ≤ (2 - γ) * D := by
  dsimp only
  rw [exclusive x T a k v w M t common]
  let b := fun i => w i * t
  have hb : γ * (2 - γ) * mass x b ≤ x j * (b j)^2 := by
    have times : mass x b = mass x w * t^2 := by
      simp only [mass, b, mul_pow, mul_assoc, Finset.sum_mul]
    rw [times, show (b j)^2 = (w j)^2 * t^2 from mul_pow _ _ _, ← mul_assoc, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right free (sq_nonneg _)
  have pos : 0 < ∑ f, Real.exp (a f) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨none, Finset.mem_univ _⟩
  have hp (f) : 0 ≤ fraction a f := (div_pos (Real.exp_pos _) pos).le
  have norm : ∑ f, fraction a f = 1 := by
    simp only [fraction, ← Finset.sum_div, div_self pos.ne']
  let h := offset k v M t
  have low := variance_lower (h := h) hp norm (by simp [h, offset, hv]) lt release
  have high : mass (fraction a) h - (∑ f, fraction a f * h f)^2 ≤
      (2 - γ) * mass (fraction a) h :=
    (sub_le_self _ (sq_nonneg _)).trans
      (le_mul_of_one_le_left (mass_nonneg hp h) (by linarith only [lt]))
  unfold scale
  constructor
  · rw [mul_add, mul_left_comm γ T]
    exact add_le_add (free_lower hx hv lt hb) (mul_le_mul_of_nonneg_left low hT)
  · rw [mul_add, mul_left_comm (2 - γ) T]
    exact add_le_add (free_upper hx hv lt hb) (mul_le_mul_of_nonneg_left high hT)

/-- Retain every coordinate except j. The coefficient of the new
column w is z j. -/
def retained (z : I → ℝ) (j i : I) : ℝ := if i = j then 0 else z i

theorem move (w z : I → ℝ) (j : I) :
    BindingPivot.basis w j *ᵥ z = fun i => retained z j i + w i * z j := by
  funext i
  have term (m) : BindingPivot.basis w j i m * z m =
      (1 : Matrix I I ℝ) i m * retained z j m + if m = j then w i * z j else 0 := by
    by_cases eq : m = j <;> simp [BindingPivot.basis, Matrix.updateCol_apply, retained, eq]
  change (∑ m, BindingPivot.basis w j i m * z m) = _
  simp_rw [term, Finset.sum_add_distrib]
  simp [Matrix.one_apply, ite_mul]

/-- Every nonzero coefficient vector has a strictly positive scale. -/
theorem scale_pos {x : I → ℝ} (hx : ∀ i, 0 < x i) {T : ℝ} (hT : 0 ≤ T)
    (a : Option I → ℝ) (k : I → ℕ) {w : I → ℝ} {j : I} (hw : w j ≠ 0)
    (M : ℝ) {z : I → ℝ} (hz : z ≠ 0) :
    0 < scale x T a k (retained z j) w M (z j) := by
  have h0 (i) := (hx i).le
  have hp (i) : 0 ≤ fraction a i := div_nonneg (Real.exp_pos _).le
    (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  apply add_pos_of_pos_of_nonneg _ (mul_nonneg hT (mass_nonneg hp _))
  by_cases pivot : z j = 0
  · obtain ⟨i, hi⟩ : ∃ i, z i ≠ 0 := by
      by_contra! all
      exact hz (funext all)
    have neq : i ≠ j := by rintro rfl; exact hi pivot
    have h := at_le_mass h0 (retained z j) i
    rw [retained, if_neg neq] at h
    exact add_pos_of_pos_of_nonneg ((mul_pos (hx i) (sq_pos_of_ne_zero hi)).trans_le h)
      (mass_nonneg h0 _)
  · apply add_pos_of_nonneg_of_pos (mass_nonneg h0 _)
    exact (mul_pos (hx j) (sq_pos_of_ne_zero (mul_ne_zero hw pivot))).trans_le
      (at_le_mass h0 (fun i => w i * z j) j)

/-- The same bounds in the matrix coordinates used for column selection. -/
theorem inBasis {x : I → ℝ} (hx : ∀ i, 0 ≤ x i) {T : ℝ} (hT : 0 ≤ T)
    (a : Option I → ℝ) (k : I → ℕ) (w : I → ℝ) (M : ℝ)
    (common : ∀ i, (k i : ℝ) * w i = M)
    {j : I} {γ : ℝ} (lt : γ < 1) (release : γ ≤ fraction a (some j))
    (free : γ * (2 - γ) * mass x w ≤ x j * (w j)^2) (z : I → ℝ) :
    let D := scale x T a k (retained z j) w M (z j)
    let Q := dotProduct z (BindingPivot.inBasis (hessian x T a k) w j *ᵥ z)
    γ * D ≤ Q ∧ Q ≤ (2 - γ) * D := by
  dsimp only
  rw [BindingPivot.inBasis, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    Matrix.vecMul_transpose, ← Matrix.mulVec_mulVec, move]
  exact bounds hx hT a k w M common lt release free (retained z j) (by simp [retained]) (z j)

/-- One coefficient per transformed coordinate. -/
def coeff (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ)
    (w : I → ℝ) (M : ℝ) (j i : I) : ℝ :=
  if i = j then mass x w + T * fraction a none * M^2
  else x i + T * fraction a (some i) * (k i : ℝ)^2

theorem scale_eq (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ)
    (w : I → ℝ) (M : ℝ) (j : I) (z : I → ℝ) :
    scale x T a k (retained z j) w M (z j) = mass (coeff x T a k w M j) z := by
  rw [diagonal]
  have step (i : I) : coeff x T a k w M j i * z i ^ 2 =
      (if i = j then (mass x w + T * fraction a none * M^2) * z j ^ 2 else 0) +
      (x i + T * fraction a (some i) * (k i : ℝ)^2) * retained z j i ^ 2 := by
    by_cases eq : i = j <;> simp [coeff, retained, eq]
  change _ = ∑ i, coeff x T a k w M j i * z i ^ 2
  simp_rw [step, Finset.sum_add_distrib]
  simp

private theorem pair_bound {ε a b e : ℝ} (hε : 0 ≤ ε) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h : e^2 ≤ ε^2 * a * b) (u v : ℝ) :
    |u * (e * v)| ≤ ε/2 * (a*u^2 + b*v^2) := by
  apply (sq_le_sq₀ (abs_nonneg _) (by positivity)).mp
  rw [sq_abs]
  calc
    _ = e^2 * (u*v)^2 := by ring
    _ ≤ ε^2 * a * b * (u*v)^2 := mul_le_mul_of_nonneg_right h (sq_nonneg _)
    _ ≤ _ := by nlinarith only [mul_nonneg (sq_nonneg ε) (sq_nonneg (a*u^2-b*v^2))]

omit [DecidableEq I] in
/-- Bound the effect of perturbing every entry. The squared test avoids
rounding a square root. It also applies to a nonsymmetric difference. -/
theorem entry_error {D : I → ℝ} (hD : ∀ i, 0 ≤ D i) {ε : ℝ} (hε : 0 ≤ ε)
    {A B : Matrix I I ℝ} (bound : ∀ i j, (A i j - B i j)^2 ≤ ε^2 * D i * D j)
    (z : I → ℝ) :
    |dotProduct z (A *ᵥ z) - dotProduct z (B *ᵥ z)| ≤
      (Fintype.card I : ℝ) * ε * mass D z := by
  rw [← dotProduct_sub, ← Matrix.sub_mulVec]
  let f := fun i => D i * (z i)^2
  simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
  calc
    _ ≤ ∑ i, ∑ j, ε/2 * (f i + f j) := by
      apply (Finset.abs_sum_le_sum_abs ..).trans
      apply Finset.sum_le_sum
      intro i _
      apply (Finset.abs_sum_le_sum_abs ..).trans
      exact Finset.sum_le_sum fun j _ => pair_bound hε (hD i) (hD j) (bound i j) (z i) (z j)
    _ = _ := by
      have each (i : I) : (∑ j, ε/2 * (f i + f j)) =
          ε/2 * ((Fintype.card I : ℝ) * f i + ∑ j, f j) := by
        rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
          nsmul_eq_mul]
      simp_rw [each]
      rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum,
        Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      change _ = (Fintype.card I : ℝ) * ε * ∑ i, f i
      ring

/-- Entry bounds in the diagonal units above imply a relative error
bound on every quadratic response. In particular, if n ε < γ and the
direction is nonzero, a positive response cannot change sign. -/
theorem relative_error {x : I → ℝ} (hx : ∀ i, 0 ≤ x i) {T : ℝ} (hT : 0 ≤ T)
    (a : Option I → ℝ) (k : I → ℕ) (w : I → ℝ) (M : ℝ)
    (common : ∀ i, (k i : ℝ) * w i = M) {j : I} {γ : ℝ}
    (pos : 0 < γ) (lt : γ < 1) (release : γ ≤ fraction a (some j))
    (free : γ * (2 - γ) * mass x w ≤ x j * (w j)^2)
    {ε : ℝ} (hε : 0 ≤ ε) (A : Matrix I I ℝ) (z : I → ℝ) :
    let D := coeff x T a k w M j
    let B := BindingPivot.inBasis (hessian x T a k) w j
    (∀ i l, (A i l - B i l)^2 ≤ ε^2 * D i * D l) →
    |dotProduct z (A *ᵥ z) - dotProduct z (B *ᵥ z)| ≤
      ((Fintype.card I : ℝ) * ε / γ) * dotProduct z (B *ᵥ z) := by
  intro D B h
  have hp (f) : 0 ≤ fraction a f := div_nonneg (Real.exp_pos _).le
    (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  have hd (i) : 0 ≤ D i := by
    unfold D coeff
    split
    · exact add_nonneg (mass_nonneg hx _) (mul_nonneg (mul_nonneg hT (hp _)) (sq_nonneg _))
    · exact add_nonneg (hx i) (mul_nonneg (mul_nonneg hT (hp _)) (sq_nonneg _))
  have lower := (inBasis hx hT a k w M common lt release free z).1
  rw [scale_eq] at lower
  apply (entry_error hd hε h z).trans
  calc
    _ = ((Fintype.card I : ℝ) * ε / γ) * (γ * mass D z) := by
      field_simp
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_left lower (by positivity)

/-- Along the common direction the only count that differs is the base.
This expression retains the small free contribution without subtracting
two large matrix terms. -/
theorem common_response (x : I → ℝ) (T : ℝ) (a : Option I → ℝ) (k : I → ℕ)
    (w : I → ℝ) (M : ℝ) (common : ∀ i, (k i : ℝ) * w i = M) :
    dotProduct w (hessian x T a k *ᵥ w) =
      mass x w + T * (M^2 * fraction a none * (1 - fraction a none)) := by
  have eq := exclusive x T a k 0 w M 1 common
  simp only [Pi.zero_apply, mul_one, zero_add] at eq
  rw [eq]
  congr 2
  simp [mass, offset]
  ring

end
end CellsProofs.Chemistry.BindingScale

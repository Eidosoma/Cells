import CellsProofs.Chemistry.IncrementSensitivity
import Mathlib.MeasureTheory.Integral.DominatedConvergence

/-! # Series near zero signed change

Set x = d/n, with initial amount n > 0 and signed change d in fmol.
The two slopes are scaled by n/RT and the mixed and signed-change
curvatures by n²/RT. Each series uses the powers of −x.
All series and error bounds below use dimensionless quantities.
-/

namespace CellsProofs.Chemistry.IncrementSeries
open MeasureTheory Set IncrementSensitivity
noncomputable section

/-- Integrating the k-th geometric derivative against the segment weight
t^m gives the extra denominator j+m+1. Only k=0,1 are needed. -/
private theorem moments (k m : ℕ) {x : ℝ} (hx : |x| < 1) :
    HasSum (fun j : ℕ => ((j+k).choose k : ℝ) / (j+m+1 : ℕ) * (-x)^j)
      (∫ t in (0:ℝ)..1, t^m / (1+t*x)^(k+1)) := by
  let F := fun (j : ℕ) (t : ℝ) => ((j+k).choose k : ℝ) * (-x)^j * t^(j+m)
  let B := fun (j : ℕ) => ((j+k).choose k : ℝ) * |x|^j
  have hb : Summable B :=
    (hasSum_choose_mul_geometric_of_norm_lt_one k
      (r := |x|) (by simpa [Real.norm_eq_abs])).summable
  have eq : HasSum (fun j => ∫ t in (0:ℝ)..1, F j t)
      (∫ t in (0:ℝ)..1, t^m / (1+t*x)^(k+1)) := by
    refine intervalIntegral.hasSum_integral_of_dominated_convergence
      (F := F) (fun j _ => B j) ?_ ?_ (ae_of_all _ fun _ _ => hb)
        intervalIntegrable_const ?_
    · exact fun j => (show Continuous (F j) by unfold F; fun_prop).aestronglyMeasurable
    · intro j
      refine ae_of_all _ fun t ht => ?_
      rw [uIoc_of_le zero_le_one] at ht
      simp only [F, B, Real.norm_eq_abs, abs_mul, abs_pow, abs_neg, Nat.abs_cast,
        abs_of_pos ht.1]
      exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ ht.1.le ht.2)
    · refine ae_of_all _ fun t ht => ?_
      rw [uIoc_of_le zero_le_one] at ht
      have small : ‖-(t*x)‖ < 1 := by
        rw [Real.norm_eq_abs, abs_neg, abs_mul, abs_of_pos ht.1]
        exact lt_of_le_of_lt (mul_le_of_le_one_left (abs_nonneg _) ht.2) hx
      have u := (hasSum_choose_mul_geometric_of_norm_lt_one k small).mul_left (t^m)
      rw [sub_neg_eq_add, ← div_eq_mul_one_div] at u
      apply u.congr_fun
      intro j
      simp only [F, neg_mul_eq_mul_neg, mul_pow, pow_add]
      ring
  apply eq.congr_fun
  intro j
  dsimp only [F]
  rw [intervalIntegral.integral_const_mul, integral_pow, one_pow, zero_pow (by omega)]
  push_cast
  ring

/-- Coefficients for the derivative in the starting amount. -/
def initialCoeff (j : ℕ) : ℝ := 1 / (j+1 : ℝ)

/-- Coefficients for the derivative in the signed change. -/
def slopeCoeff (j : ℕ) : ℝ := 1 / (j+2 : ℝ)

/-- Coefficients for the derivative in both arguments. -/
def mixedCoeff (j : ℕ) : ℝ := -((j+1 : ℝ) / (j+2 : ℝ))

/-- Coefficients for the second derivative in the signed change. -/
def bendCoeff (j : ℕ) : ℝ := -((j+1 : ℝ) / (j+3 : ℝ))

private theorem divisor {x t : ℝ} (hx : |x| < 1) (ht : t ∈ uIcc (0:ℝ) 1) : 1+t*x ≠ 0 := by
  rw [uIcc_of_le zero_le_one] at ht
  have h : |t*x| < 1 := by
    rw [abs_mul, abs_of_nonneg ht.1]
    exact lt_of_le_of_lt (mul_le_of_le_one_left (abs_nonneg _) ht.2) hx
  linarith [(abs_lt.mp h).1]

private theorem end_pos {n x : ℝ} (hn : 0 < n) (hx : |x| < 1) : 0 < n+n*x := by
  rw [show n + n*x = n*(1+x) by ring]
  exact mul_pos hn (by linarith [(abs_lt.mp hx).1])

theorem initial_series {rt n x : ℝ} (ht : 0 < rt) (hn : 0 < n) (hx : |x| < 1) :
    HasSum (fun j : ℕ => initialCoeff j * (-x)^j)
      (n / rt * DividedPotential.sensitivity rt (n*x) n) := by
  have h := moments 0 0 hx
  simp only [Nat.add_zero, Nat.choose_zero_right, Nat.cast_one, Nat.cast_add,
    zero_add, pow_one, pow_zero] at h
  rw [initial_mean rt hn (end_pos hn hx), ← intervalIntegral.integral_const_mul]
  convert h using 1
  apply intervalIntegral.integral_congr
  intro t hit
  have htx := divisor hx hit
  dsimp only
  rw [show n+t*(n*x) = n*(1+t*x) by ring]
  field_simp

theorem slope_series {rt n x : ℝ} (ht : 0 < rt) (hn : 0 < n) (hx : |x| < 1) :
    HasSum (fun j : ℕ => slopeCoeff j * (-x)^j)
      (n / rt * incrementSlope rt n (n*x)) := by
  have h := moments 0 1 hx
  simp only [Nat.add_zero, Nat.choose_zero_right, Nat.cast_one, Nat.cast_add,
    zero_add, pow_one, show ∀ z : ℝ, z+1+1=z+2 from fun z => by ring] at h
  unfold incrementSlope
  rw [← intervalIntegral.integral_const_mul]
  convert h using 1
  apply intervalIntegral.integral_congr
  intro t hit
  have htx := divisor hx hit
  change n / rt * (rt*t/(n+t*(n*x))) = t/(1+t*x)
  rw [show n+t*(n*x) = n*(1+t*x) by ring]
  field_simp
  ring

theorem mixed_series {rt n x : ℝ} (ht : 0 < rt) (hn : 0 < n) (hx : |x| < 1) :
    HasSum (fun j : ℕ => mixedCoeff j * (-x)^j)
      (n^2 / rt * mixed rt n (n*x)) := by
  have h := (moments 1 1 hx).neg
  simp only [Nat.choose_one_right, Nat.cast_add, Nat.cast_one, pow_one,
    show (1:ℕ)+1=2 from rfl, show ∀ z : ℝ, z+1+1=z+2 from fun z => by ring] at h
  simp only [mixedCoeff, neg_mul]
  unfold mixed
  rw [← intervalIntegral.integral_const_mul]
  rw [← intervalIntegral.integral_neg] at h
  convert h using 1
  apply intervalIntegral.integral_congr
  intro t hit
  have htx := divisor hx hit
  dsimp only
  rw [show n+t*(n*x) = n*(1+t*x) by ring, mul_pow]
  field_simp
  ring

theorem curvature_series {rt n x : ℝ} (ht : 0 < rt) (hn : 0 < n) (hx : |x| < 1) :
    HasSum (fun j : ℕ => bendCoeff j * (-x)^j)
      (n^2 / rt * incrementCurvature rt n (n*x)) := by
  have h := (moments 1 2 hx).neg
  simp only [Nat.choose_one_right, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat,
    show (1:ℕ)+1=2 from rfl, show ∀ z : ℝ, z+2+1=z+3 from fun z => by ring] at h
  simp only [bendCoeff, neg_mul]
  rw [← intervalIntegral.integral_neg] at h
  unfold incrementCurvature
  rw [← intervalIntegral.integral_const_mul]
  convert h using 1
  apply intervalIntegral.integral_congr
  intro t hit
  have htx := divisor hx hit
  change n^2 / rt * (-rt*t^2/(n+t*(n*x))^2) = -(t^2/(1+t*x)^2)
  rw [show n+t*(n*x) = n*(1+t*x) by ring, mul_pow]
  field_simp
  ring

private theorem initial_bound (j : ℕ) : |initialCoeff j| ≤ 1 := by
  unfold initialCoeff
  rw [abs_of_pos (by positivity), div_le_iff₀ (by positivity)]
  linarith [(Nat.cast_nonneg (α := ℝ) j)]

private theorem slope_bound (j : ℕ) : |slopeCoeff j| ≤ 1 := by
  unfold slopeCoeff
  rw [abs_of_pos (by positivity), div_le_iff₀ (by positivity)]
  linarith [(Nat.cast_nonneg (α := ℝ) j)]

private theorem mixed_bound (j : ℕ) : |mixedCoeff j| ≤ 1 := by
  unfold mixedCoeff
  rw [abs_neg, abs_of_pos (by positivity), div_le_iff₀ (by positivity)]
  linarith

private theorem bend_bound (j : ℕ) : |bendCoeff j| ≤ 1 := by
  unfold bendCoeff
  rw [abs_neg, abs_of_pos (by positivity), div_le_iff₀ (by positivity)]
  linarith

/-- Truncate before index N. This bounds the omitted terms and is independent
of the order used to evaluate the finite polynomial. -/
theorem truncation {x a y : ℝ} {c : ℕ → ℝ} (h : HasSum (fun j => c j * (-x)^j) y)
    (hc : ∀ j, |c j| ≤ 1) (hx : |x| ≤ a) (ha : a < 1) (N : ℕ) :
    |y - ∑ j ∈ Finset.range N, c j * (-x)^j| ≤ a^N / (1-a) := by
  have hz := (abs_nonneg x).trans hx
  have tail := (hasSum_nat_add_iff' N).mpr h
  have major := (hasSum_geometric_of_lt_one hz ha).mul_left (a^N)
  rw [← Real.norm_eq_abs, div_eq_mul_inv]
  apply tail.norm_le_of_bounded major
  intro j
  rw [Real.norm_eq_abs, abs_mul, abs_pow, abs_neg, ← pow_add, add_comm N]
  exact (mul_le_of_le_one_left (by positivity) (hc _)).trans
    (pow_le_pow_left₀ (abs_nonneg _) hx _)

/-- A sufficient local rounding contract for real arguments of magnitude at
most two. The product map can also be the identity for a fused last operation.
The argument error is a separate hypothesis. Exponent scaling is outside this contract. -/
structure Arithmetic where
  store : ℝ → ℝ
  product : ℝ → ℝ
  store_error : ∀ z, |z| ≤ 2 → |store z - z| ≤ 1/2^52
  product_error : ∀ z, |z| ≤ 2 → |product z - z| ≤ 1/2^52

/-- Evaluate N terms starting at coefficient j, largest index innermost. -/
def horner (op : Arithmetic) (c : ℕ → ℝ) (x : ℝ) : ℕ → ℕ → ℝ
  | _, 0 => 0
  | j, 1 => op.store (c j)
  | j, N+2 => op.store (op.product (-x * horner op c x (j+1) (N+1)) + op.store (c j))

private theorem stage (op : Arithmetic) {c x z p q : ℝ}
    (hc : |c| ≤ 1) (hz : |z| ≤ 1/8) (hd : |z-x| ≤ 1/2^55)
    (hp : |p| ≤ 2) (he : |p - q| ≤ 4/2^52) :
    let y := op.store (op.product (-z*p) + op.store c)
    |y| ≤ 2 ∧ |y - (c - x*q)| ≤ 4/2^52 := by
  have hx : |x| ≤ 1/6 := by
    rw [abs_le] at hz hd ⊢
    constructor <;> linarith
  have prod : |-z*p| ≤ 1/4 := by
    rw [abs_mul, abs_neg]
    exact (mul_le_mul hz hp (abs_nonneg _) (by norm_num)).trans (by norm_num)
  have shift : |(z-x)*p| ≤ 1/2^55 * 2 := by
    rw [abs_mul]
    exact mul_le_mul hd hp (abs_nonneg _) (by norm_num)
  have err : |x*(p-q)| ≤ 1/6 * (4/2^52) := by
    rw [abs_mul]
    exact mul_le_mul hx he (abs_nonneg _) (by norm_num)
  have ec := op.store_error c (by linarith)
  have ep := op.product_error (-z*p) (by linarith)
  have raw : |op.product (-z*p) + op.store c| ≤ 3/2 := by
    rw [abs_le] at hc prod ec ep ⊢
    constructor <;> linarith
  have es := op.store_error _ (le_trans raw (by norm_num : (3:ℝ)/2 ≤ 2))
  dsimp
  rw [abs_le] at raw es ec ep err shift
  constructor
  · rw [abs_le]
    constructor <;> linarith only [raw, es]
  · rw [abs_le]
    constructor <;> linarith only [ec, ep, es, err, shift]

/-- The small ratio damps the propagated error, so the absolute bound
does not grow with the number of stages. -/
theorem horner_error (op : Arithmetic) {c : ℕ → ℝ} {x z : ℝ}
    (hc : ∀ j, |c j| ≤ 1) (hz : |z| ≤ 1/8) (hd : |z-x| ≤ 1/2^55) (j N : ℕ) :
    |horner op c z j N| ≤ 2 ∧
    |horner op c z j N - ∑ i ∈ Finset.range N, c (j+i) * (-x)^i| ≤ 4/2^52 := by
  induction N generalizing j with
  | zero => simp [horner]; norm_num
  | succ N ih =>
    have step :
        (∑ i ∈ Finset.range (N+1), c (j+i) * (-x)^i) =
        c j - x * ∑ i ∈ Finset.range N, c (j+1+i) * (-x)^i := by
      rw [Finset.sum_range_succ', add_comm, sub_eq_add_neg, ← neg_mul, Finset.mul_sum]
      simp only [Nat.add_zero, pow_zero, mul_one]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      rw [show j + (i+1) = j+1+i by omega, pow_succ]
      ring
    rw [step]
    cases N with
    | zero =>
      simp only [horner, Finset.range_zero, Finset.sum_empty, mul_zero, sub_zero]
      have a := hc j
      have b := op.store_error (c j) (by linarith)
      constructor
      · rw [abs_le] at a b ⊢
        constructor <;> linarith
      · linarith
    | succ N => exact stage op (hc j) hz hd (ih (j+1)).1 (ih (j+1)).2

/-- A bound in the normalized units of the series, first for truncation alone
and then for the result including coefficient storage and arithmetic. -/
def Certified (op : Arithmetic) (c : ℕ → ℝ) (x z y : ℝ) : Prop :=
  |y - ∑ j ∈ Finset.range 19, c j * (-x)^j| < 8/10^18 ∧
  |horner op c z 0 19 - y| < 1/10^15

private theorem input_bound {x z : ℝ} (hz : |z| ≤ 1/8) (hd : |z-x| ≤ 1/2^55) :
    |x| ≤ 1/8+1/2^55 := by
  rw [abs_le] at hz hd ⊢
  constructor <;> linarith

private theorem certify (op : Arithmetic) {x z y : ℝ} {c : ℕ → ℝ}
    (h : HasSum (fun j => c j * (-x)^j) y) (hc : ∀ j, |c j| ≤ 1)
    (hz : |z| ≤ 1/8) (hd : |z-x| ≤ 1/2^55) : Certified op c x z y := by
  have hx := input_bound hz hd
  have trunc := lt_of_le_of_lt (truncation h hc hx (by norm_num) 19)
    (by norm_num : ((1:ℝ)/8+1/2^55)^19/(1-(1/8+1/2^55)) < 8/10^18)
  have hor := (horner_error op hc hz hd 0 19).2
  simp only [Nat.zero_add] at hor
  refine ⟨trunc, ?_⟩
  rw [abs_lt] at trunc ⊢
  rw [abs_le] at hor
  constructor <;> linarith

/-- Four degree-18 polynomials, including either sign of the change, both
switching points and the removable singularity at zero. The computed ratio z
chooses the branch. Its absolute error relative to the exact x is a premise. -/
theorem degree18 (op : Arithmetic) {rt n x z : ℝ} (ht : 0 < rt) (hn : 0 < n)
    (hz : |z| ≤ 1/8) (hd : |z-x| ≤ 1/2^55) :
    Certified op initialCoeff x z (n / rt * DividedPotential.sensitivity rt (n*x) n) ∧
    Certified op slopeCoeff x z (n / rt * incrementSlope rt n (n*x)) ∧
    Certified op mixedCoeff x z (n^2 / rt * mixed rt n (n*x)) ∧
    Certified op bendCoeff x z (n^2 / rt * incrementCurvature rt n (n*x)) := by
  have h : |x| < 1 := by linarith [input_bound hz hd]
  exact ⟨certify op (initial_series ht hn h) initial_bound hz hd,
    certify op (slope_series ht hn h) slope_bound hz hd,
    certify op (mixed_series ht hn h) mixed_bound hz hd,
    certify op (curvature_series ht hn h) bend_bound hz hd⟩

/-- Order is guaranteed for sufficiently separated normalized targets. A
comparison of neighbouring floating-point arguments may have a smaller gap. -/
theorem separated_order {op : Arithmetic} {c : ℕ → ℝ} {x y a b u v : ℝ}
    (hx : Certified op c x a u) (hy : Certified op c y b v) (h : 2/10^15 ≤ v-u) :
    horner op c a 0 19 < horner op c b 0 19 := by
  linarith [(abs_lt.mp hx.2).2, (abs_lt.mp hy.2).1]

end
end CellsProofs.Chemistry.IncrementSeries

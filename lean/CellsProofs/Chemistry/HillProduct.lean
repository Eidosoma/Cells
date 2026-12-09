import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! # A product of instantaneous Hill factors

The independent coordinates are the natural logs of strictly positive free
concentrations in mM. A read has one sign, a log half-saturation in the same
units and a real Hill exponent. Padding has unit factor and zero slope.
-/

namespace CellsProofs.Chemistry.HillProduct

open scoped BigOperators
noncomputable section

inductive Form | activation | inhibition | padding deriving DecidableEq

structure Read where
  form : Form
  logHalf : ℝ
  exponent : ℝ

def logResponse (b c t : ℝ) : ℝ := -Real.log (1 + Real.exp (b * (t - c)))

def logRead (r : Read) (t : ℝ) : ℝ :=
  match r.form with
  | .activation => logResponse (-r.exponent) r.logHalf t
  | .inhibition => logResponse r.exponent r.logHalf t
  | .padding => 0

/-- The stable native log sensitivity uses the complementary scalar factor. -/
def slope (r : Read) (t : ℝ) : ℝ :=
  match r.form with
  | .activation => r.exponent * Real.exp (logResponse r.exponent r.logHalf t)
  | .inhibition => -r.exponent * Real.exp (logResponse (-r.exponent) r.logHalf t)
  | .padding => 0

variable {ι : Type*} [Fintype ι]

def logProduct (reads : ι → Read) (t : ι → ℝ) : ℝ := ∑ i, logRead (reads i) (t i)

def response (reads : ι → Read) (t : ι → ℝ) : ℝ := Real.exp (logProduct reads t)

/-- The power form also gives a value at zero concentration. -/
def concentrationFactor (r : Read) (x : ℝ) : ℝ :=
  let q := (x / Real.exp r.logHalf) ^ r.exponent
  match r.form with
  | .activation => q / (1 + q)
  | .inhibition => 1 / (1 + q)
  | .padding => 1

theorem positive_concentration (r : Read) {x : ℝ} (hx : 0 < x) :
    concentrationFactor r x = Real.exp (logRead r (Real.log x)) := by
  obtain ⟨f, c, n⟩ := r
  let z := n * (Real.log x - c)
  have hq : (x / Real.exp c) ^ n = Real.exp z := by
    rw [Real.rpow_def_of_pos (div_pos hx (Real.exp_pos c)), Real.log_div hx.ne' (Real.exp_ne_zero c),
      Real.log_exp, mul_comm]
  have he := Real.exp_pos z
  cases f with
  | activation =>
    change (x / Real.exp c) ^ n / (1 + (x / Real.exp c) ^ n) =
      Real.exp (-Real.log (1 + Real.exp (-n * (Real.log x - c))))
    rw [hq, neg_mul, Real.exp_neg z, Real.exp_neg, Real.exp_log (by positivity)]
    field_simp
    ring
  | inhibition =>
    change 1 / (1 + (x / Real.exp c) ^ n) = Real.exp (-Real.log (1 + Real.exp z))
    rw [hq, Real.exp_neg, Real.exp_log (by positivity), one_div]
  | padding => simp [concentrationFactor, logRead]

theorem zero_concentration (r : Read) (hn : 0 < r.exponent) :
    concentrationFactor r 0 = (if r.form = .activation then 0 else 1) := by
  obtain ⟨f, c, n⟩ := r
  cases f <;> simp [concentrationFactor, Real.zero_rpow (ne_of_gt hn)]

theorem zero_activation_product (reads : ι → Read) (x : ι → ℝ) (j : ι)
    (h : (reads j).form = .activation) (hn : 0 < (reads j).exponent) (hx : x j = 0) :
    ∏ i, concentrationFactor (reads i) (x i) = 0 := by
  apply Finset.prod_eq_zero (Finset.mem_univ j)
  simp [hx, zero_concentration _ hn, h]

theorem logResponse_nonpos (b c t : ℝ) : logResponse b c t ≤ 0 :=
  neg_nonpos.mpr (Real.log_nonneg (le_add_of_nonneg_right (Real.exp_pos _).le))

theorem scalar_bounds (r : Read) (t : ℝ) : 0 < Real.exp (logRead r t) ∧ Real.exp (logRead r t) ≤ 1 := by
  refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr ?_⟩
  cases r with | mk f c n => cases f <;> simp [logRead, logResponse_nonpos]

theorem product_eq (reads : ι → Read) (t : ι → ℝ) :
    response reads t = ∏ i, Real.exp (logRead (reads i) (t i)) :=
  Real.exp_sum _ _

theorem product_bounds (reads : ι → Read) (t : ι → ℝ) :
    0 < response reads t ∧ response reads t ≤ 1 := by
  rw [product_eq]
  exact ⟨Finset.prod_pos fun i _ => (scalar_bounds _ _).1,
    Finset.prod_le_one (fun i _ => (scalar_bounds _ _).1.le) (fun i _ => (scalar_bounds _ _).2)⟩

private theorem logResponse_deriv (b c t : ℝ) :
    HasDerivAt (logResponse b c) (-b * Real.exp (logResponse (-b) c t)) t := by
  have hp : 0 < 1 + Real.exp (b * (t - c)) := by positivity
  have hn : 0 < 1 + Real.exp (-b * (t - c)) := by positivity
  have d := (((((hasDerivAt_id t).sub_const c).const_mul b).exp.const_add 1).log hp.ne').neg
  convert d using 1
  rw [logResponse, Real.exp_neg, Real.exp_log hn, neg_mul b (t - c), Real.exp_neg]
  simp only [id_eq, mul_one]
  field_simp [(Real.exp_pos _).ne', hp.ne']
  ring

theorem read_sensitivity (r : Read) (t : ℝ) : HasDerivAt (logRead r) (slope r t) t := by
  obtain ⟨f, c, n⟩ := r
  cases f with
  | activation => simpa [logRead, slope] using logResponse_deriv (-n) c t
  | inhibition => exact logResponse_deriv n c t
  | padding => exact hasDerivAt_const _ _

/-- Hold all inputs but one fixed. The log sensitivity of the whole product is
the log sensitivity reported for that read, even in a mixed activation/inhibition row. -/
theorem product_sensitivity [DecidableEq ι] (reads : ι → Read) (t : ι → ℝ) (j : ι) :
    HasDerivAt (fun x => logProduct reads (Function.update t j x)) (slope (reads j) (t j)) (t j) := by
  let C := ∑ i ∈ Finset.univ.erase j, logRead (reads i) (t i)
  have decomp (x : ℝ) : logProduct reads (Function.update t j x) = C + logRead (reads j) x := by
    unfold logProduct
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ j), Function.update_self]
    congr 1
    apply Finset.sum_congr rfl
    intro i hi
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
  simpa only [decomp] using (read_sensitivity (reads j) (t j)).const_add C

theorem slope_bounds (r : Read) (hn : 0 ≤ r.exponent) (t : ℝ) :
    match r.form with
    | .activation => 0 ≤ slope r t ∧ slope r t ≤ r.exponent
    | .inhibition => -r.exponent ≤ slope r t ∧ slope r t ≤ 0
    | .padding => slope r t = 0 := by
  obtain ⟨f, c, n⟩ := r
  have bound (b : ℝ) := Real.exp_le_one_iff.mpr (logResponse_nonpos b c t)
  cases f with
  | activation => exact ⟨mul_nonneg hn (Real.exp_pos _).le, mul_le_of_le_one_right hn (bound _)⟩
  | inhibition =>
    change -n ≤ -n * _ ∧ -n * _ ≤ 0
    rw [neg_mul]
    exact ⟨neg_le_neg (mul_le_of_le_one_right hn (bound _)), neg_nonpos.mpr (mul_nonneg hn (Real.exp_pos _).le)⟩
  | padding => rfl

/-- A fixed multiplicative dependence on two independently varied inputs has
equal opposite-corner products, also with an arbitrary fixed background scale. -/
theorem four_corners (a b : Read) (background x₁ x₂ y₁ y₂ : ℝ) :
    let f := fun x y => background * Real.exp (logRead a x + logRead b y)
    f x₁ y₁ * f x₂ y₂ = f x₁ y₂ * f x₂ y₁ := by
  simp only [Real.exp_add]
  ring

end
end CellsProofs.Chemistry.HillProduct

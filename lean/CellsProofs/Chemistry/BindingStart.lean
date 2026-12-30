import CellsProofs.Chemistry.BindingTrial

/-! # An explicit starting point for mutually exclusive releases

Use a unit binder total and unit form constants in the mM frame, as
in the signed release checks. Each ligand demand is positive. Leave
the relative weights of the release forms proportional to demand.
Choose the largest base weight that caps every free contribution
and the base weight itself by the available reserve r. The result
controls the residual at the start without solving for the root. -/

namespace CellsProofs.Chemistry.BindingStart

open BindingMultiplicity BindingEnsemble BindingDemand

noncomputable section

variable {I : Type*} [Fintype I] {k : I → ℕ} {s t : I → ℝ} {r b : ℝ}

/-- The relative weights are b for the base and sᵢ for the releases.
Use their logarithms to construct a trial in log concentration. -/
def start (k : I → ℕ) (s : I → ℝ) (b : ℝ) (i : I) : ℝ :=
  (Real.log b - Real.log (s i)) / k i

def limit (k : I → ℕ) (s : I → ℝ) (r : ℝ) : Option I → ℝ
  | none => r
  | some i => s i * ((k i : ℝ) * r) ^ k i

/-- Take a minimum over the base and all release forms, including ties. -/
theorem choose (hk : ∀ i, 0 < k i) (hs : ∀ i, 0 < s i) (hr : 0 < r) :
    ∃ b, 0 < b ∧ (∀ f, b ≤ limit k s r f) ∧ ∃ f, b = limit k s r f := by
  obtain ⟨f, _, least⟩ := Finset.univ.exists_min_image (limit k s r) Finset.univ_nonempty
  refine ⟨limit k s r f, ?_, fun i => least i (Finset.mem_univ _), f, rfl⟩
  cases f with
  | none => exact hr
  | some i => exact mul_pos (hs i) (pow_pos (mul_pos (Nat.cast_pos.mpr (hk i)) hr) _)

omit [Fintype I] in
private theorem power (hk : ∀ i, 0 < k i) (hs : ∀ i, 0 < s i) (hb : 0 < b) (i : I) :
    Real.exp (start k s b i) ^ k i = b / s i := by
  rw [← Real.exp_nat_mul, start, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr (hk i).ne'),
    Real.exp_sub, Real.exp_log hb, Real.exp_log (hs i)]

omit [Fintype I] in
theorem free_iff (hk : ∀ i, 0 < k i) (hs : ∀ i, 0 < s i) (hr : 0 < r) (hb : 0 < b) (i : I) :
    Real.exp (start k s b i) / k i ≤ r ↔ b ≤ limit k s r (some i) := by
  have kn : 0 < (k i : ℝ) := Nat.cast_pos.mpr (hk i)
  rw [div_le_iff₀ kn, limit, mul_comm r, mul_comm (s i), ← div_le_iff₀ (hs i), ← power hk hs hb]
  exact ⟨fun h => pow_le_pow_left₀ (Real.exp_pos _).le h _,
    fun h => le_of_pow_le_pow_left₀ (hk i).ne' (mul_pos kn hr).le h⟩

variable [DecidableEq I]

theorem fractions (hk : ∀ i, 0 < k i) (hs : ∀ i, 0 < s i) (hb : 0 < b) :
    let a := weights k (start k s b)
    let z := b + ∑ i, s i
    fraction a none = b / z ∧ ∀ i, fraction a (some i) = s i / z := by
  intro a z
  have base : Real.exp (a none) = 1 := by simp [a, weights, logWeight, counts]
  have rel (i) : Real.exp (a (some i)) = s i / b := by
    have eq : a (some i) = -((k i : ℝ) * start k s b i) := by
      simp [a, weights, logWeight, counts, ite_mul]
    rw [eq, Real.exp_neg, Real.exp_nat_mul, power hk hs hb, inv_div]
  have part : (∑ f, Real.exp (a f)) = z / b := by
    rw [Fintype.sum_option, base]
    simp only [rel, ← Finset.sum_div, z, add_div, div_self hb.ne']
  constructor
  · rw [fraction, base, part, one_div, inv_div]
  · intro i
    rw [fraction, rel, part, div_div_div_cancel_right₀ hb.ne']

/-- No release share falls below its requested fraction. The sum of
the excess shares and of the base share is the available reserve. -/
theorem shares (hk : ∀ i, 0 < k i) (hs : ∀ i, 0 < s i) (hb : 0 < b)
    (sum : r + ∑ i, s i = 1) (cap : b ≤ r) :
    let a := weights k (start k s b)
    fraction a none ≤ r ∧ ∀ i, s i ≤ fraction a (some i) ∧ fraction a (some i) - s i ≤ r := by
  intro a
  have den : 0 < b + ∑ i, s i :=
    add_pos_of_pos_of_nonneg hb (Finset.sum_nonneg fun i _ => (hs i).le)
  have small : b + ∑ i, s i ≤ 1 := by linarith only [sum,cap]
  have lower (i) : s i ≤ fraction a (some i) := by
    rw [(fractions hk hs hb).2]
    exact (le_div_iff₀ den).mpr (mul_le_of_le_one_right (hs i).le small)
  have pos : 0 < ∑ f, Real.exp (a f) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have base : 0 ≤ fraction a none := div_nonneg (Real.exp_pos _).le pos.le
  have norm : ∑ f, fraction a f = 1 := by
    simp only [fraction, ← Finset.sum_div, div_self pos.ne']
  rw [Fintype.sum_option] at norm
  have excess : ∑ i, (fraction a (some i) - s i) = r - fraction a none := by
    rw [Finset.sum_sub_distrib]
    linarith only [sum, norm]
  have nonneg (i) (_ : i ∈ Finset.univ) := sub_nonneg.mpr (lower i)
  have all := Finset.sum_nonneg nonneg
  rw [excess] at all
  refine ⟨sub_nonneg.mp all, fun i => ⟨lower i, ?_⟩⟩
  exact (Finset.single_le_sum nonneg (Finset.mem_univ i)).trans
    (excess.le.trans (sub_le_self _ base))

/-- At least one constraint is tight. Thus the projected reserve at
this trial is at least r and at most (number of ligands + 1) r. -/
theorem reserve (hk : ∀ i, 0 < k i) (hs : ∀ i, 0 < s i) (hb : 0 < b)
    (hr : 0 < r) (sum : r + ∑ i, s i = 1)
    (cap : ∀ f, b ≤ limit k s r f) (tight : ∃ f, b = limit k s r f) :
    let u := start k s b
    let a := weights k u
    let stock := fraction a none + pool k (fun i => Real.exp (u i))
    r ≤ stock ∧ stock ≤ (Fintype.card I + 1 : ℝ) * r := by
  intro u a stock
  have kn (i) := (Nat.cast_pos.mpr (hk i) : 0 < (k i : ℝ))
  have nn (i) (_ : i ∈ Finset.univ) := (div_pos (Real.exp_pos (u i)) (kn i)).le
  constructor
  · obtain ⟨f, hit⟩ := tight
    cases f with
    | none =>
      have eq : b = r := hit
      have base : fraction a none = r := by
        rw [(fractions hk hs hb).1, eq, sum, div_one]
      unfold stock pool
      rw [base]
      exact le_add_of_nonneg_right (Finset.sum_nonneg nn)
    | some i =>
      have h : r ≤ Real.exp (u i) / k i := by
        rw [le_div_iff₀ (kn i), mul_comm r]
        apply le_of_pow_le_pow_left₀ (hk i).ne' (Real.exp_pos _).le
        rw [power hk hs hb, le_div_iff₀ (hs i), mul_comm]
        exact hit.ge
      have base : 0 ≤ fraction a none :=
        div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
      exact h.trans ((Finset.single_le_sum nn (Finset.mem_univ i)).trans
        (le_add_of_nonneg_left base))
  · have base := (shares hk hs hb sum (cap none)).1
    have free : pool k (fun i => Real.exp (u i)) ≤ Fintype.card I * r := by
      have h := Finset.sum_le_card_nsmul Finset.univ (fun i => Real.exp (u i) / k i) r
        (fun i _ => (free_iff hk hs hr hb i).mpr (cap (some i)))
      simpa only [Finset.card_univ, nsmul_eq_mul, pool] using h
    unfold stock
    linarith only [base, free]

/-- For negative totals, set sᵢ = −tᵢ/kᵢ. The trial residual is bounded
by kᵢ times the original reserve. The trial demand stays within r of
the original demand in every coordinate. -/
theorem residual (hk : ∀ i, 0 < k i) (ht : ∀ i, t i < 0) (hb : 0 < b)
    (hr : 0 < 1 + pool k t)
    (cap : ∀ f, b ≤ limit k (fun i => -t i / k i) (1 + pool k t) f) (i : I) :
    let u := start k (fun j => -t j / k j) b
    let e := inventory k u - t
    let R := 1 + pool k t
    |e i| ≤ k i * R ∧ |demand k (t + e) 1 i - demand k t 1 i| ≤ R := by
  intro u e R
  let d := fun j => -t j / (k j : ℝ)
  have kn (j) := (Nat.cast_pos.mpr (hk j) : 0 < (k j : ℝ))
  have hd (j) : 0 < d j := div_pos (neg_pos.mpr (ht j)) (kn j)
  have sum : R + ∑ j, d j = 1 := by
    simp [R, pool, d, neg_div]
  let a := weights k u
  let x := fun j => Real.exp (u j)
  have bal : balance k x (inventory k u) 1 a :=
    BindingDemand.of_equilibrium (fun _ => 0) u rfl
  have eq : e i / k i = x i / k i - (fraction a (some i) - d i) := by
    have s := congrArg (fun y => y / (k i : ℝ)) (bal i)
    dsimp only at s
    rw [one_mul, mul_div_cancel_right₀ _ (kn i).ne', sub_div] at s
    simp only [e, Pi.sub_apply, d, neg_div, sub_div]
    linarith only [s]
  have upper : x i / k i ≤ R := (free_iff hk hd hr hb i).mpr (cap (some i))
  have lower : 0 ≤ x i / k i := (div_pos (Real.exp_pos _) (kn i)).le
  have f : d i ≤ fraction a (some i) ∧ fraction a (some i) - d i ≤ R :=
    (shares hk hd hb sum (cap none)).2 i
  have bound : |e i / k i| ≤ R := by
    rw [eq, abs_le]
    exact ⟨by simpa only [zero_sub] using sub_le_sub lower f.2,
      by simpa only [sub_zero] using sub_le_sub upper (sub_nonneg.mpr f.1)⟩
  constructor
  · rw [abs_div, abs_of_pos (kn i), div_le_iff₀ (kn i), mul_comm R] at bound
    exact bound
  · rw [demand, demand, Pi.add_apply, one_mul, ← sub_div, show -(t i + e i) - -t i = -e i by ring,
      neg_div, abs_neg]
    exact bound

end
end CellsProofs.Chemistry.BindingStart

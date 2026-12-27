import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Normed.Ring.InfiniteSum
import Mathlib.Data.Real.Pi.Bounds
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # The first two lags of a stationary periodic cube

Time is in units of one exchange interval. For a stationary source, the
predictor and the last withdrawal have the same strength. Their time
weights sum to 1 on [0,1] and to 2 − t on [1,2]. Split the integral at z.
On [z,2] each spatial mode has exponent x = 4π² D Δt |f|². On [0,z]
use t = z u² and bound the one-axis overlap directly.

The Gaussian image representation and the Fourier expansion of a cube
reading its own wake are inputs. For the 7/8 cube we prove the coefficient
mass bound from the squared sinc weights. The real identities do not
assert a floating-point quadrature error.
-/

namespace CellsProofs.Tissue.PeriodicShortLag
open MeasureTheory
noncomputable section

def late (z x : ℝ) : ℝ :=
  (∫ t in z..1, Real.exp (-(x * t))) +
  ∫ t in (1:ℝ)..2, (2 - t) * Real.exp (-(x * t))

/-- The spatial mean has a nonzero time weight even at zero decay. -/
theorem late_zero (z : ℝ) : late z 0 = 3/2 - z := by
  have h : (∫ t in (1 : ℝ)..2, 2 - t) = 1/2 := by
    have hh := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (1 : ℝ)) (b := 2)
      (f := fun t => 2*t - t*t/2) (f' := fun t => 2 - t)
      (fun t _ => by
        have hd := hasDerivAt_id' t
        convert (hd.const_mul 2).sub ((hd.mul hd).div_const 2) using 1
        ring)
      ((continuous_const.sub continuous_id).intervalIntegrable _ _)
    rw [hh]
    norm_num
  simp only [late, zero_mul, neg_zero, Real.exp_zero, mul_one, h,
    intervalIntegral.integral_const, smul_eq_mul]
  ring

/-- To enclose the time integral for an uncertain decay constant, put
the upper endpoint into the whole expression for the lower bound, and
conversely. Individual terms in its closed form need not have this order. -/
theorem late_antitone {z : ℝ} (hz : 0 ≤ z) (hz' : z ≤ 1) : Antitone (late z) := by
  intro x y h
  have cont (a : ℝ) : Continuous (fun t : ℝ => Real.exp (-(a*t))) :=
    Real.continuous_exp.comp (continuous_const.mul continuous_id).neg
  have both (a : ℝ) : Continuous (fun t : ℝ => (2-t) * Real.exp (-(a*t))) :=
    (continuous_const.sub continuous_id).mul (cont a)
  have cmp {t : ℝ} (ht : 0 ≤ t) : Real.exp (-(y*t)) ≤ Real.exp (-(x*t)) :=
    Real.exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right h ht))
  unfold late
  apply add_le_add
  · exact intervalIntegral.integral_mono_on hz' ((cont y).intervalIntegrable _ _)
      ((cont x).intervalIntegrable _ _) fun _ ht => cmp (hz.trans ht.1)
  · refine intervalIntegral.integral_mono_on (by norm_num : (1:ℝ) ≤ 2)
      ((both y).intervalIntegrable _ _) ((both x).intervalIntegrable _ _) fun _ ht => ?_
    exact mul_le_mul_of_nonneg_left (cmp (zero_le_one.trans ht.1)) (sub_nonneg.mpr ht.2)

/-- Exact integral for a nonzero squared frequency, independent of the
engine's quadrature nodes. -/
theorem late_nonzero (z : ℝ) {x : ℝ} (hx : x ≠ 0) :
    late z x = Real.exp (-(x*z)) / x - Real.exp (-x) * (1 - Real.exp (-x)) / x^2 := by
  have hc : Continuous (fun t => Real.exp (-(x*t))) :=
    Real.continuous_exp.comp (continuous_const.mul continuous_id).neg
  have h₁ := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := z) (b := 1)
    (f := fun t => -Real.exp (-(x*t)) / x) (f' := fun t => Real.exp (-(x*t)))
    (fun t _ => by
      convert ((((hasDerivAt_id' t).const_mul x).neg.exp).neg.div_const x) using 1
      field_simp)
    (hc.intervalIntegrable _ _)
  have h₂ := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (1 : ℝ)) (b := 2)
    (f := fun t => ((t-2)/x + 1/x^2) * Real.exp (-(x*t)))
    (f' := fun t => (2-t) * Real.exp (-(x*t)))
    (fun t _ => by
      have hd := hasDerivAt_id' t
      convert ((((hd.sub_const 2).div_const x).add_const (1/x^2)).mul
        (hd.const_mul x).neg.exp) using 1
      field_simp
      ring)
    (((continuous_const.sub continuous_id).mul hc).intervalIntegrable _ _)
  simp only [late, h₁, h₂, mul_one, show -(x * 2) = -x + -x by ring, Real.exp_add]
  field_simp
  ring

/-- Each omitted mode with x ≥ 1 contributes at most its value at the split. -/
theorem late_bound {z x : ℝ} (hz : z ≤ 1) (hx : 1 ≤ x) :
    0 ≤ late z x ∧ late z x ≤ Real.exp (-(x*z)) := by
  constructor
  · exact add_nonneg
      (intervalIntegral.integral_nonneg hz fun _ _ => (Real.exp_pos _).le)
      (intervalIntegral.integral_nonneg (by norm_num : (1 : ℝ) ≤ 2)
        fun t ht => mul_nonneg (sub_nonneg.mpr ht.2) (Real.exp_pos _).le)
  · rw [late_nonzero z (by linarith : x ≠ 0)]
    have h : 0 ≤ 1 - Real.exp (-x) := sub_nonneg.mpr
      (Real.exp_le_one_iff.mpr (by linarith))
    exact (sub_le_self _ (div_nonneg (mul_nonneg (Real.exp_pos _).le h)
      (sq_nonneg x))).trans (div_le_self (Real.exp_pos _).le hx)

/-- A single cutoff bounds the entire positive tail. Here ι indexes
only omitted modes, including multiplicities in their weights. -/
theorem tail_bound {ι : Type} {w x : ι → ℝ} {z M T : ℝ}
    (hz : z ≤ 1) (hw : ∀ i, 0 ≤ w i) (hs : Summable w) (hm : ∑' i, w i ≤ M)
    (hx : ∀ i, 1 ≤ x i) (ht : ∀ i, T ≤ x i * z) :
    0 ≤ ∑' i, w i * late z (x i) ∧
    ∑' i, w i * late z (x i) ≤ M * Real.exp (-T) := by
  have lo (i : ι) := mul_nonneg (hw i) (late_bound hz (hx i)).1
  have hi (i : ι) : w i * late z (x i) ≤ w i * Real.exp (-T) :=
    mul_le_mul_of_nonneg_left ((late_bound hz (hx i)).2.trans
      (Real.exp_le_exp.mpr (neg_le_neg (ht i)))) (hw i)
  have h := hs.mul_right (Real.exp (-T))
  refine ⟨tsum_nonneg lo, ((h.of_nonneg_of_le lo hi).tsum_le_tsum hi h).trans ?_⟩
  rw [tsum_mul_right]
  exact mul_le_mul_of_nonneg_right hm (Real.exp_pos _).le

/-- For this specialization the width is 7/8 of the periodic box. The
zero mode occurs once and n > 0 combines the pair +n and -n. -/
def axisMass (n : ℕ) : ℝ :=
  if n = 0 then 1 else
    2 * Real.sin (Real.pi * (7/8) * n)^2 / (Real.pi * (7/8) * n)^2

theorem axis_nonneg (n : ℕ) : 0 ≤ axisMass n := by
  unfold axisMass
  split <;> positivity

/-- The replay uses these π bounds. In particular (πw)² exceeds four. -/
theorem axis_scale :
    Real.pi ∈ Set.Ioo 3.14159265358979323846 3.14159265358979323847 ∧
    4 < (Real.pi * (7/8))^2 := by
  refine ⟨⟨Real.pi_gt_d20, Real.pi_lt_d20⟩, ?_⟩
  have h : 2 < Real.pi * (7/8) := by linarith only [Real.pi_gt_three]
  nlinarith

theorem positive_mode (n : ℕ) (hn : 0 < n) :
    axisMass n ≤ 1 / (2 * (n:ℝ)^2) := by
  have k : 0 < (n:ℝ) := by exact_mod_cast hn
  rw [axisMass, if_neg hn.ne', mul_pow]
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have bound := Real.sin_sq_le_one (Real.pi * (7/8) * n)
  nlinarith only [mul_le_mul_of_nonneg_right bound (sq_nonneg (n:ℝ)),
    mul_le_mul_of_nonneg_right axis_scale.2.le (sq_nonneg (n:ℝ))]

/-- Telescope 1/(k+1)² ≤ 1/k - 1/(k+1) after the first positive mode. -/
theorem axis_mass : Summable axisMass ∧ ∑' n, axisMass n ≤ 2 := by
  have partial_bound (n : ℕ) :
      ∑ i ∈ Finset.range (n+2), axisMass i ≤ 2 - 1 / (2 * ((n:ℝ)+1)) := by
    induction n with
    | zero =>
      have h := positive_mode 1 (by decide)
      have one : axisMass 0 = 1 := by simp [axisMass]
      norm_num [Finset.sum_range_succ, one] at h ⊢
      linarith
    | succ n ih =>
      have split : 1 / (2 * ((n:ℝ) + 2)^2) ≤
          1 / (2 * ((n:ℝ)+1)) - 1 / (2 * ((n:ℝ)+2)) := by
        have a : 0 < 2 * ((n:ℝ) + 1) := by positivity
        have b : 0 < 2 * ((n:ℝ) + 2) := by positivity
        rw [div_sub_div 1 1 a.ne' b.ne', div_le_div_iff₀ (by positivity) (mul_pos a b)]
        nlinarith [Nat.cast_nonneg (α := ℝ) n]
      rw [Finset.sum_range_succ]
      have h := positive_mode (n+2) (by omega)
      push_cast at h ⊢
      rw [show (n:ℝ) + 1 + 1 = n + 2 by ring]
      linarith only [ih, h, split]
  have all_n (n : ℕ) : ∑ i ∈ Finset.range n, axisMass i ≤ 2 := by
    refine (Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.range_mono (by omega : n ≤ n+2)) (fun i _ _ => axis_nonneg i)).trans ?_
    exact (partial_bound n).trans (sub_le_self _ (by positivity))
  exact ⟨summable_of_sum_range_le axis_nonneg all_n, Real.tsum_le_of_sum_range_le axis_nonneg all_n⟩

/-- Group signs along each axis. Ordered triples retain permutations. -/
def cubeMass (p : ℕ × ℕ × ℕ) : ℝ := axisMass p.1 * (axisMass p.2.1 * axisMass p.2.2)

theorem cube_mass : Summable cubeMass ∧ ∑' p, cubeMass p ≤ 8 := by
  obtain ⟨h, upper⟩ := axis_mass
  have hp : 0 ≤ axisMass := axis_nonneg
  have h₂ := h.mul_of_nonneg h hp hp
  have h₃ := h.mul_of_nonneg h₂ hp (fun p => mul_nonneg (hp p.1) (hp p.2))
  refine ⟨h₃, ?_⟩
  unfold cubeMass
  rw [← h.tsum_mul_tsum h₂ h₃, ← h.tsum_mul_tsum h h₂, ← sq, ← pow_succ']
  exact (pow_le_pow_left₀ (tsum_nonneg axis_nonneg) upper 3).trans (by norm_num)

/-- The omitted modes can be any subset beyond the cutoff. No mass
or summability hypothesis on the coefficients remains for this cube. -/
theorem cube_tail (omitted : Set (ℕ × ℕ × ℕ)) {z T : ℝ} (x : omitted → ℝ)
    (hz : z ≤ 1) (hx : ∀ i, 1 ≤ x i) (ht : ∀ i, T ≤ x i * z) :
    0 ≤ ∑' i : omitted, cubeMass i * late z (x i) ∧
    ∑' i : omitted, cubeMass i * late z (x i) ≤ 8 * Real.exp (-T) := by
  have pos (p : ℕ × ℕ × ℕ) : 0 ≤ cubeMass p :=
    mul_nonneg (axis_nonneg _) (mul_nonneg (axis_nonneg _) (axis_nonneg _))
  obtain ⟨hs, h⟩ := cube_mass
  exact tail_bound (w := fun i : omitted => cubeMass i) hz (fun i => pos i) (hs.subtype omitted)
    ((hs.tsum_subtype_le cubeMass omitted pos).trans h) hx ht

def early (z : ℝ) (g : ℝ → ℝ) : ℝ := ∫ u in (0:ℝ)..1, 2*z*u*(g u)^3

/-- Integrate the unwrapped linear overlap in the square-root time variable. -/
theorem early_linear (z a b : ℝ) :
    early z (fun u => a - b*u) =
      z * (a^3 - 2*a^2*b + 3/2*a*b^2 - 2/5*b^3) := by
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (0:ℝ)) (b := 1)
    (f := fun u => z * (a^3*u^2 - 2*a^2*b*u^3 + 3/2*a*b^2*u^4 - 2/5*b^3*u^5))
    (f' := fun u => 2*z*u*(a-b*u)^3) (fun u _ => by
      convert (((((hasDerivAt_pow 2 u).const_mul (a^3)).sub
        ((hasDerivAt_pow 3 u).const_mul (2*a^2*b))).add
        ((hasDerivAt_pow 4 u).const_mul (3/2*a*b^2))).sub
        ((hasDerivAt_pow 5 u).const_mul (2/5*b^3)) |>.const_mul z) using 1
      norm_num
      ring)
    (((continuous_const.mul continuous_id).mul
      ((continuous_const.sub (continuous_const.mul continuous_id)).pow 3)).intervalIntegrable _ _)
  rw [early, h]
  ring

/-- A uniform one-axis bound controls the integrated three-dimensional
response. Both the linear approximation f and the true overlap g are
evaluated at t = z u². The factor 3 comes from the three axes. -/
theorem early_bound {z a δ : ℝ} {f g : ℝ → ℝ}
    (hz : 0 ≤ z) (hf : ContinuousOn f (Set.Icc 0 1)) (hg : ContinuousOn g (Set.Icc 0 1))
    (h : ∀ u ∈ Set.Icc (0:ℝ) 1, 0 ≤ f u ∧ f u ≤ g u ∧ g u ≤ a ∧ g u - f u ≤ δ) :
    early z f ≤ early z g ∧ early z g ≤ early z f + z * (3*a^2*δ) := by
  let w (u : ℝ) := 2*z*u
  have hw : Continuous w := continuous_const.mul continuous_id
  have wi : IntervalIntegrable w volume 0 1 := hw.intervalIntegrable _ _
  have area : (∫ u in (0:ℝ)..1, w u) = z := by
    simpa [early, w] using early_linear z 1 0
  have fi := (hw.continuousOn.mul (hf.pow 3)).intervalIntegrable_of_Icc (μ := volume) zero_le_one
  have gi := (hw.continuousOn.mul (hg.pow 3)).intervalIntegrable_of_Icc (μ := volume) zero_le_one
  constructor
  · apply intervalIntegral.integral_mono_on zero_le_one fi gi
    intro u hu
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (h u hu).1 (h u hu).2.1 3)
      (mul_nonneg (by positivity) hu.1)
  · have cmp : ∀ u ∈ Set.Icc (0:ℝ) 1,
        w u * (g u)^3 ≤ w u * (f u)^3 + w u * (3*a^2*δ) := by
      intro u hu
      obtain ⟨hp, hfg, hga, he⟩ := h u hu
      have hfa := hfg.trans hga
      have hgp := hp.trans hfg
      have ha := hgp.trans hga
      have hq : (g u)^2 + g u * f u + (f u)^2 ≤ 3*a^2 := by
        nlinarith [pow_le_pow_left₀ hp hfa 2, pow_le_pow_left₀ hgp hga 2,
          mul_le_mul hga hfa hp ha]
      rw [← mul_add]
      apply mul_le_mul_of_nonneg_left _ (mul_nonneg (by positivity) hu.1)
      have hd := mul_le_mul hq he (sub_nonneg.mpr hfg) (by positivity)
      linarith only [hd]
    have hi := wi.mul_const (3*a^2*δ)
    have hint := intervalIntegral.integral_mono_on zero_le_one gi (fi.add hi) cmp
    rw [intervalIntegral.integral_add fi hi, intervalIntegral.integral_mul_const, area] at hint
    exact hint

/-- In the unit-box order test the earlier local withdrawal is
1/8 − 2⁻⁵⁵ zmol. Here short includes the later 1/4 zmol withdrawal.
The threshold below is a hypothesis checked by the separate enclosure
calculation. It is not a statement about the engine's quadrature. -/
theorem nominal_margin {short h : ℝ} (hs : short ≤ 0.414074208424125355)
    (hp : h ≤ 4 / 2^56) :
    1.96 / 10^15 <
      2427774404183945 / 2^52 - (1/8 - 1/2^55) - short - h := by
  linarith only [hs, hp]

end
end CellsProofs.Tissue.PeriodicShortLag

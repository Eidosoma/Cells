import CellsProofs.Tissue.PeriodicContact
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! # Free diffusion in the retained periodic modes

For a Fourier frequency of magnitude f cycles/µm, use the heat equation's
modal rate 4π² D f² in s⁻¹. Each pair below stores the delayed and recent
parts of one **signed** coefficient. The observable at an interval boundary
is their sum. There are no new withdrawals or outstanding peer differences.
This concerns the spectrum, independently of short-lag concentration offers.
-/

namespace CellsProofs.Tissue.PeriodicDiffusion
open PeriodicContact
noncomputable section

def rate (D f : ℝ) := 4 * Real.pi^2 * D * f^2

def fraction (D f t : ℝ) := Real.exp (-(rate D f * t))

def coeff (s : ℝ × ℝ) := s.1 + s.2

/-- Iterate the contact recurrence with no new source, including a possible
recent coefficient left over from the last active interval. -/
def quiet (D f dt : ℝ) (s : ℝ × ℝ) : ℕ → ℝ × ℝ
  | 0 => s
  | n+1 => step (rate D f * dt) 0 (quiet D f dt s n)

theorem quiet_coeff (D f dt : ℝ) (s : ℝ × ℝ) (n : ℕ) :
    coeff (quiet D f dt s n) = fraction D f (n * dt) * coeff s := by
  induction n with
  | zero => simp [quiet, fraction]
  | succ n ih =>
    rw [quiet, relax, coeff, add_zero]
    change fraction D f dt * coeff (quiet D f dt s n) = _
    rw [ih, ← mul_assoc]
    unfold fraction
    rw [← Real.exp_add, Nat.cast_succ]
    ring_nf

/-- A spectrum-only restart preserves the next quiet state. Short-lag
buffers need a full checkpoint when reconstructing the offer itself. -/
theorem quiet_restart (D f dt : ℝ) (s : ℝ × ℝ) (n : ℕ) :
    quiet D f dt (coeff s, 0) (n+1) = quiet D f dt s (n+1) := by
  rw [quiet, quiet, relax, relax]
  change (Real.exp _ * coeff (quiet D f dt (coeff s, 0) n), (0 : ℝ)) =
    (Real.exp _ * coeff (quiet D f dt s n), 0)
  rw [quiet_coeff, quiet_coeff]
  simp [coeff]

theorem uniform (D dt : ℝ) (s : ℝ × ℝ) (n : ℕ) :
    coeff (quiet D 0 dt s n) = coeff s := by
  simp [quiet_coeff, fraction, rate]

/-- The exponential really solves the unforced modal equation. -/
theorem evolves (D f a t : ℝ) :
    HasDerivAt (fun u => fraction D f u * a)
      (-rate D f * (fraction D f t * a)) t := by
  have h := (((hasDerivAt_id' t).const_mul (rate D f)).neg.exp).mul_const a
  unfold fraction
  convert h using 1
  ring

/-- Conversely, the recurrence samples every continuous solution of that
equation. Use an integrating factor on just the simulated time interval. -/
theorem samples_solution (D f dt : ℝ) (s : ℝ × ℝ) (n : ℕ) (hdt : 0 ≤ dt)
    (u : ℝ → ℝ) (h₀ : u 0 = coeff s)
    (hc : ContinuousOn u (Set.Icc 0 (n * dt)))
    (hu : ∀ t ∈ Set.Ioo 0 (n * dt), HasDerivAt u (-rate D f * u t) t) :
    coeff (quiet D f dt s n) = u (n * dt) := by
  rw [quiet_coeff, ← h₀]
  have ht : 0 ≤ (n : ℝ) * dt := mul_nonneg (Nat.cast_nonneg _) hdt
  rcases ht.eq_or_lt with he | he
  · simp [← he, fraction]
  let g (t : ℝ) := Real.exp (rate D f * t) * u t
  have hg : ContinuousOn g (Set.Icc 0 (n * dt)) :=
    (Real.continuous_exp.comp (continuous_const.mul continuous_id)).continuousOn.mul hc
  have hd : ∀ t ∈ Set.Ioo 0 (n * dt), HasDerivAt g 0 t := by
    intro t h
    have ha := (((hasDerivAt_id' t).const_mul (rate D f)).exp).mul (hu t h)
    convert ha using 1
    ring
  obtain ⟨_, _, hz⟩ := exists_hasDerivAt_eq_slope g (fun _ => 0) he hg hd
  have eq := sub_eq_zero.mp ((div_eq_zero_iff.mp hz.symm).resolve_right (sub_ne_zero.mpr he.ne'))
  simp only [g, mul_zero, Real.exp_zero, one_mul] at eq
  rw [fraction, Real.exp_neg, ← eq, ← mul_assoc, inv_mul_cancel₀ (Real.exp_ne_zero _), one_mul]

/-- The measured amplitude of a sine/cosine pair has one decay factor
regardless of how the starting signal splits between the two phases. -/
def amplitude (a b : ℝ × ℝ) := Real.sqrt (coeff a ^ 2 + coeff b ^ 2)

theorem amplitude_decay (D f dt : ℝ) (a b : ℝ × ℝ) (n : ℕ) :
    amplitude (quiet D f dt a n) (quiet D f dt b n) =
      fraction D f (n * dt) * amplitude a b := by
  unfold amplitude
  have h : 0 < fraction D f (n * dt) := Real.exp_pos _
  rw [quiet_coeff, quiet_coeff, mul_pow, mul_pow, ← mul_add,
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq h.le]

theorem harmonic (D f t : ℝ) (k : ℕ) :
    fraction D (k * f) t = fraction D f t ^ (k^2) := by
  unfold fraction rate
  rw [← Real.exp_nat_mul, Nat.cast_pow]
  ring_nf

/-- Any shared nonzero D cancels when two amplitudes reach the same
fraction of their own starting value. Frequencies are in cycles per µm. -/
theorem same_fraction_iff {D : ℝ} (hD : 0 < D) (f g u v : ℝ) :
    fraction D f u = fraction D g v ↔ f^2 * u = g^2 * v := by
  have h : 0 < 4 * Real.pi^2 * D := by positivity
  unfold fraction rate
  rw [Real.exp_injective.eq_iff, neg_inj, mul_assoc (4 * Real.pi^2 * D),
    mul_assoc (4 * Real.pi^2 * D), mul_right_inj' h.ne']

theorem pitch_scaling {D L M : ℝ} (hD : 0 < D) (hL : 0 < L) (hM : 0 < M) (u v : ℝ) :
    fraction D (1/L) u = fraction D (1/M) v ↔ v = u * (M/L)^2 := by
  rw [same_fraction_iff hD]
  field_simp
  constructor <;> intro h <;> linarith

theorem double_frequency {D f : ℝ} (hD : 0 < D) (hf : f ≠ 0) (u v : ℝ) :
    fraction D f u = fraction D (2*f) v ↔ v = u/4 := by
  rw [same_fraction_iff hD, mul_pow, mul_comm (2 ^ 2 : ℝ), mul_assoc,
      mul_right_inj' (pow_ne_zero 2 hf)]
  constructor <;> intro h <;> linarith

/-- Strict damping for every nonzero frequency at positive elapsed time. -/
theorem damping {D t : ℝ} (hD : 0 < D) (ht : 0 < t) (f : ℝ) :
    0 < fraction D f t ∧ fraction D f t ≤ 1 ∧
      (fraction D f t < 1 ↔ f ≠ 0) := by
  unfold fraction rate
  refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (neg_nonpos.mpr (by positivity)), ?_⟩
  rw [Real.exp_lt_one_iff, neg_lt_zero]
  constructor
  · rintro h rfl
    simp at h
  · intro h
    positivity

/-- In a finite orthonormal spectrum the sum of squares cannot grow.
At positive elapsed time equality holds exactly when all initially excited
modes have frequency zero. Delayed and recent terms may have opposite signs. -/
theorem squares {ι : Type*} (I : Finset ι) (f : ι → ℝ) (s : ι → ℝ × ℝ)
    {D dt : ℝ} (hD : 0 < D) (hdt : 0 < dt) {n : ℕ} (hn : 0 < n) :
    let before := ∑ i ∈ I, coeff (s i) ^ 2
    let after := ∑ i ∈ I, coeff (quiet D (f i) dt (s i) n) ^ 2
    after ≤ before ∧ (after = before ↔ ∀ i ∈ I, f i ≠ 0 → coeff (s i) = 0) := by
  dsimp only
  have ht : 0 < (n : ℝ) * dt := mul_pos (Nat.cast_pos.mpr hn) hdt
  have le (i : ι) (_ : i ∈ I) :
      coeff (quiet D (f i) dt (s i) n) ^ 2 ≤ coeff (s i) ^ 2 := by
    obtain ⟨hp, hb, _⟩ := damping hD ht (f i)
    rw [quiet_coeff, mul_pow]
    exact mul_le_of_le_one_left (sq_nonneg _) (pow_le_one₀ hp.le hb)
  refine ⟨Finset.sum_le_sum le, (Finset.sum_eq_sum_iff_of_le le).trans ?_⟩
  constructor
  · intro h i hi hf
    by_contra hs
    obtain ⟨hp, _, hb⟩ := damping hD ht (f i)
    apply (ne_of_lt _ (h i hi))
    rw [quiet_coeff, mul_pow]
    exact mul_lt_of_lt_one_left (sq_pos_of_ne_zero hs)
      (pow_lt_one₀ hp.le (hb.mpr hf) (by decide))
  · intro h i hi
    by_cases hf : f i = 0
    · rw [hf, uniform]
    · rw [quiet_coeff, h i hi hf, mul_zero]

/-- Positive and negative indices denote the sine and cosine partners.
For a rectangular box the three axial rates add. -/
theorem three_axes (D fx fy fz : ℝ) :
    rate D (Real.sqrt (fx^2 + fy^2 + fz^2)) =
      rate D fx + rate D fy + rate D fz := by
  unfold rate
  rw [Real.sq_sqrt (by positivity)]
  ring

/-- If every retained frequency in I has magnitude at least g, the
slowest allowed squared amplitude bounds the entire sum of squares.
The homogeneous mode must be excluded when g > 0. -/
theorem spectral_gap {ι : Type*} (I : Finset ι) (f : ι → ℝ) (s : ι → ℝ × ℝ)
    {D dt g : ℝ} (hD : 0 ≤ D) (hdt : 0 ≤ dt) (n : ℕ)
    (hg : ∀ i ∈ I, g^2 ≤ f i ^ 2) :
    (∑ i ∈ I, coeff (quiet D (f i) dt (s i) n) ^ 2) ≤
      fraction D g (n * dt) ^ 2 * ∑ i ∈ I, coeff (s i) ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  rw [quiet_coeff, mul_pow]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  apply pow_le_pow_left₀ (Real.exp_pos _).le
  simp only [fraction, rate, Real.exp_le_exp, neg_le_neg_iff]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (hg i hi) (by positivity)) (by positivity)

end
end CellsProofs.Tissue.PeriodicDiffusion

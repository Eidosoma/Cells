import CellsProofs.Tissue.PeriodicOffer
import CellsProofs.Tissue.PeriodicShortLag

/-! # Reading a periodic wake after a displacement

In the unit box, the lag-zero prediction uses the current cube center.
The previous interval uses the earlier center. After a displacement on
one axis only that second weight acquires a cosine factor. We split time
at z as in PeriodicShortLag. The Fourier and Gaussian representations
are physical inputs. PeriodicOverlap gives the one-axis geometry and
tail moment used in the early bound. The lemmas concern real arithmetic. -/

namespace CellsProofs.Tissue.PeriodicMotion
open CellsProofs.Tissue.PeriodicShortLag MeasureTheory
noncomputable section

/-- The part of the late-time response that follows the previous center. -/
def previous (z x : ℝ) : ℝ :=
  (∫ t in z..1, t * Real.exp (-(x*t))) +
    ∫ t in (1:ℝ)..2, (2-t) * Real.exp (-(x*t))

def moved (z x phase : ℝ) : ℝ := late z x - (1 - Real.cos phase) * previous z x

private theorem decay_cont (x : ℝ) : Continuous (fun t : ℝ => Real.exp (-(x*t))) :=
  Real.continuous_exp.comp (continuous_const.mul continuous_id).neg

private theorem ramp_cont (x : ℝ) : Continuous (fun t : ℝ => t * Real.exp (-(x*t))) :=
  continuous_id.mul (decay_cont x)

private theorem fall_cont (x : ℝ) : Continuous (fun t : ℝ => (2-t) * Real.exp (-(x*t))) :=
  (continuous_const.sub continuous_id).mul (decay_cont x)

/-- Superpose a stationary prediction and a displaced previous interval.
The lag-zero term vanishes for t ≥ 1. -/
theorem moved_split (z x phase : ℝ) :
    moved z x phase =
      (∫ t in z..1, ((1-t) + Real.cos phase*t) * Real.exp (-(x*t))) +
        Real.cos phase * ∫ t in (1:ℝ)..2, (2-t) * Real.exp (-(x*t)) := by
  have h := decay_cont x
  have g := (ramp_cont x).intervalIntegrable (μ := volume) z 1
  have split : (∫ t in z..1, ((1-t) + Real.cos phase*t) * Real.exp (-(x*t))) =
      (∫ t in z..1, Real.exp (-(x*t))) -
        (1-Real.cos phase) * ∫ t in z..1, t * Real.exp (-(x*t)) := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub
      (h.intervalIntegrable z 1) (g.const_mul (1-Real.cos phase))]
    congr 1
    funext t
    ring
  rw [split, moved, previous, late]
  ring

/-- The previous weight has no sign changes and is dominated by the
combined stationary weight. -/
theorem previous_bounds {z : ℝ} (hz : 0 ≤ z) (hz' : z ≤ 1) (x : ℝ) :
    0 ≤ previous z x ∧ previous z x ≤ late z x := by
  unfold previous late
  constructor
  · exact add_nonneg
      (intervalIntegral.integral_nonneg hz' fun _ ht =>
        mul_nonneg (hz.trans ht.1) (Real.exp_pos _).le)
      (intervalIntegral.integral_nonneg (by norm_num : (1:ℝ) ≤ 2) fun _ ht =>
        mul_nonneg (sub_nonneg.mpr ht.2) (Real.exp_pos _).le)
  · have h := decay_cont x
    refine add_le_add (intervalIntegral.integral_mono_on hz'
      ((ramp_cont x).intervalIntegrable z 1) (h.intervalIntegrable z 1) ?_) le_rfl
    exact fun _ ht => mul_le_of_le_one_left (Real.exp_pos _).le ht.2

/-- The two endpoint evaluations of the closed form bound the whole
previous weight, even though the formula contains cancellation. -/
theorem previous_antitone {z : ℝ} (hz : 0 ≤ z) (hz' : z ≤ 1) :
    Antitone (previous z) := by
  intro x y h
  have cmp {t : ℝ} (ht : 0 ≤ t) : Real.exp (-(y*t)) ≤ Real.exp (-(x*t)) :=
    Real.exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right h ht))
  have fst (r : ℝ) := (ramp_cont r).intervalIntegrable (μ := volume) z 1
  have snd (r : ℝ) := (fall_cont r).intervalIntegrable (μ := volume) 1 2
  unfold previous
  apply add_le_add
  · refine intervalIntegral.integral_mono_on hz' (fst y) (fst x) fun _ ht => ?_
    exact mul_le_mul_of_nonneg_left (cmp (hz.trans ht.1)) (hz.trans ht.1)
  · refine intervalIntegral.integral_mono_on (by norm_num : (1:ℝ) ≤ 2)
      (snd y) (snd x) fun _ ht => ?_
    exact mul_le_mul_of_nonneg_left (cmp (zero_le_one.trans ht.1)) (sub_nonneg.mpr ht.2)

theorem previous_zero (z : ℝ) : previous z 0 = 1 - z^2/2 := by
  have h := late_zero z
  have linear := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := z) (b := 1)
    (f := fun t : ℝ => t*t/2) (f' := fun t => t) (fun t _ => by
      have hd := hasDerivAt_id' t
      convert (hd.mul hd).div_const 2 using 1
      ring) (continuous_id.intervalIntegrable _ _)
  simp only [previous, late, zero_mul, neg_zero, Real.exp_zero, mul_one,
    intervalIntegral.integral_const, smul_eq_mul] at h ⊢
  rw [linear]
  linarith

/-- Closed form of the lag-one time weight for a nonconstant mode. -/
theorem previous_nonzero (z : ℝ) {x : ℝ} (hx : x ≠ 0) :
    previous z x = ((1+x*z) * Real.exp (-(x*z)) -
      Real.exp (-x) * (2 - Real.exp (-x))) / x^2 := by
  have h := decay_cont x
  have current := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := z) (b := 1)
    (f := fun t => ((t-1)/x + 1/x^2) * Real.exp (-(x*t)))
    (f' := fun t => (1-t) * Real.exp (-(x*t))) (fun t _ => by
      have hd := hasDerivAt_id' t
      convert ((((hd.sub_const 1).div_const x).add_const (1/x^2)).mul
        ((hd.const_mul x).neg.exp)) using 1
      field_simp
      ring)
    (((continuous_const.sub continuous_id).mul h).intervalIntegrable _ _)
  have split : late z x - previous z x = ∫ t in z..1, (1-t) * Real.exp (-(x*t)) := by
    rw [late, previous, add_sub_add_right_eq_sub,
      ← intervalIntegral.integral_sub (h.intervalIntegrable z 1)
        ((ramp_cont x).intervalIntegrable z 1)]
    simp only [sub_mul, one_mul]
  rw [current, late_nonzero z hx] at split
  simp only [mul_one, sub_self, zero_div, zero_add] at split
  rw [← sub_sub_cancel (Real.exp (-(x*z)) / x - Real.exp (-x) * (1 - Real.exp (-x)) / x^2)
    (previous z x), split]
  field_simp
  ring

/-- A negative phase factor can reverse an individual mode. Its magnitude
still admits the stationary upper bound. -/
theorem moved_abs {z : ℝ} (hz : 0 ≤ z) (hz' : z ≤ 1) (x phase : ℝ) :
    |moved z x phase| ≤ late z x := by
  obtain ⟨hn, hu⟩ := previous_bounds hz hz' x
  have h := mul_le_mul_of_nonneg_right (Real.neg_one_le_cos phase) hn
  have g := mul_le_mul_of_nonneg_right (Real.cos_le_one phase) hn
  rw [moved, abs_le]
  constructor <;> linarith

/-- Bound both sides of the signed omitted sum with the stationary
tail for a 7/8 cube. No cancellation in this sum is assumed. -/
theorem moved_tail (omitted : Set (ℕ × ℕ × ℕ)) {z T : ℝ} (x phase : omitted → ℝ)
    (hz : 0 ≤ z) (hz' : z ≤ 1) (hx : ∀ i, 1 ≤ x i) (ht : ∀ i, T ≤ x i * z) :
    |∑' i : omitted, cubeMass i * moved z (x i) (phase i)| ≤ 8 * Real.exp (-T) := by
  have pos (p : ℕ × ℕ × ℕ) : 0 ≤ cubeMass p :=
    mul_nonneg (axis_nonneg _) (mul_nonneg (axis_nonneg _) (axis_nonneg _))
  have cmp (i : omitted) : ‖cubeMass i * moved z (x i) (phase i)‖ ≤
      cubeMass i * Real.exp (-T) := by
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pos _)]
    exact mul_le_mul_of_nonneg_left (((moved_abs hz hz' _ _).trans
      (late_bound hz' (hx i)).2).trans (Real.exp_le_exp.mpr (neg_le_neg (ht i)))) (pos _)
  obtain ⟨hs, h⟩ := cube_mass
  have s := (hs.subtype omitted).mul_right (Real.exp (-T))
  have b := s.of_nonneg_of_le (fun i => norm_nonneg _) cmp
  rw [← Real.norm_eq_abs]
  refine (norm_tsum_le_tsum_norm b).trans ((b.tsum_le_tsum cmp s).trans ?_)
  rw [tsum_mul_right]
  exact mul_le_mul_of_nonneg_right ((hs.tsum_subtype_le cubeMass omitted pos).trans h)
    (Real.exp_pos _).le

/-- For a shift q/4 along one axis, use n = kq where k is its mode
number. Signed frequencies give the same cosine. -/
theorem quarter_loss (n : ℕ) :
    1 - Real.cos (n * (Real.pi/2)) =
      if n % 4 = 0 then 0 else if n % 4 = 2 then 2 else 1 := by
  have r : (n : ℝ) = (↑(n%4) : ℝ) + 4 * ↑(n/4) := by
    exact_mod_cast (Nat.mod_add_div n 4).symm
  rw [show (n : ℝ) * (Real.pi/2) =
    (↑(n%4) : ℝ) * (Real.pi/2) + ↑(n/4)*(2*Real.pi) by
      conv => lhs; rw [r]
      ring, Real.cos_add_nat_mul_two_pi]
  have h : n%4 = 0 ∨ n%4 = 1 ∨ n%4 = 2 ∨ n%4 = 3 := by omega
  rcases h with h | h | h | h
  · simp [h]
  · simp [h, Real.cos_pi_div_two]
  · rw [h]
    norm_num [show (2:ℝ) * (Real.pi / 2) = Real.pi by ring]
  · rw [h]
    norm_num [show (3:ℝ) * (Real.pi / 2) = Real.pi / 2 + Real.pi by ring,
      Real.cos_add_pi, Real.cos_pi_div_two]

/-- Changing the representative by a period does not change the
previous-center term. Only the moved axis has this phase factor. -/
theorem wrap (z x d : ℝ) (k : ℕ) :
    moved z x (2*Real.pi*k*(d-1)) = moved z x (2*Real.pi*k*d) := by
  rw [moved, moved, show 2*Real.pi*k*(d-1) =
    2*Real.pi*k*d + (-(k : ℤ) : ℤ)*(2*Real.pi) by push_cast; ring,
    Real.cos_add_int_mul_two_pi]

/-- For t ≤ 1, two transverse axes have the same unshifted overlap.
Along the moved axis mix the present and previous positions. -/
def blend (t a b : ℝ) := a^2 * ((1-t)*a + t*b)

theorem blend_bounds {t a b u v A δ : ℝ} (ht : t ∈ Set.Icc (0:ℝ) 1)
    (ha : 0 ≤ a ∧ a ≤ u ∧ u ≤ A ∧ u - a ≤ δ)
    (hb : 0 ≤ b ∧ b ≤ v ∧ v ≤ A ∧ v - b ≤ δ) :
    blend t a b ≤ blend t u v ∧ blend t u v ≤ blend t a b + 3*A^2*δ := by
  obtain ⟨h0, h1⟩ := ht
  have hw := sub_nonneg.mpr h1
  obtain ⟨pa, au, ua, du⟩ := ha
  obtain ⟨pb, bv, va, dv⟩ := hb
  have pos := pa.trans (au.trans ua)
  have pd := (sub_nonneg.mpr au).trans du
  have expand := add_le_add (mul_le_mul_of_nonneg_left du hw)
    (mul_le_mul_of_nonneg_left dv h0)
  have bound : (1-t)*u + t*v ≤ A := by
    linarith only [mul_le_mul_of_nonneg_left ua hw, mul_le_mul_of_nonneg_left va h0]
  have delta : ((1-t)*u + t*v) - ((1-t)*a + t*b) ≤ δ := by linarith only [expand]
  have monotone := add_le_add (mul_le_mul_of_nonneg_left au hw)
    (mul_le_mul_of_nonneg_left bv h0)
  unfold blend
  refine ⟨mul_le_mul (pow_le_pow_left₀ pa au 2) monotone (by positivity) (sq_nonneg u), ?_⟩
  have h₁ := mul_le_mul (pow_le_pow_left₀ pa (au.trans ua) 2) delta
    (sub_nonneg.mpr monotone) (sq_nonneg A)
  have h₂ := mul_le_mul (mul_le_mul du (show u + a ≤ 2*A by linarith)
    (add_nonneg (pa.trans au) pa) pd) bound
    (add_nonneg (mul_nonneg hw (pa.trans au)) (mul_nonneg h0 (pb.trans bv))) (by positivity)
  linarith only [h₁, h₂]

def earlyMoved (z : ℝ) (f g : ℝ → ℝ) : ℝ :=
  ∫ u in (0:ℝ)..1, 2*z*u * blend (z*u^2) (f u) (g u)

private theorem blend_int (z : ℝ) {f g : ℝ → ℝ} (hf : ContinuousOn f (Set.Icc 0 1))
    (hg : ContinuousOn g (Set.Icc 0 1)) :
    IntervalIntegrable (fun u => 2*z*u * blend (z*u^2) (f u) (g u)) volume 0 1 := by
  have ht : ContinuousOn (fun u : ℝ => z*u^2) (Set.Icc 0 1) :=
    continuousOn_const.mul (continuousOn_id.pow 2)
  exact (continuousOn_const.mul continuousOn_id |>.mul ((hf.pow 2).mul
    (((continuousOn_const.sub ht).mul hf).add (ht.mul hg)))).intervalIntegrable_of_Icc zero_le_one

/-- The same one-axis enclosure width works across the early time
interval. No bound on a time derivative of the overlap is needed. -/
theorem early_moved_bound {z A δ : ℝ} (hz : z ∈ Set.Icc (0:ℝ) 1)
    {f g u v : ℝ → ℝ} (hf : ContinuousOn f (Set.Icc 0 1)) (hg : ContinuousOn g (Set.Icc 0 1))
    (hu : ContinuousOn u (Set.Icc 0 1)) (hv : ContinuousOn v (Set.Icc 0 1))
    (transverse : ∀ a ∈ Set.Icc (0:ℝ) 1, 0 ≤ f a ∧ f a ≤ u a ∧ u a ≤ A ∧ u a - f a ≤ δ)
    (axial : ∀ a ∈ Set.Icc (0:ℝ) 1, 0 ≤ g a ∧ g a ≤ v a ∧ v a ≤ A ∧ v a - g a ≤ δ) :
    earlyMoved z f g ≤ earlyMoved z u v ∧
      earlyMoved z u v ≤ earlyMoved z f g + z*(3*A^2*δ) := by
  have ht (a : ℝ) (ha : a ∈ Set.Icc (0:ℝ) 1) : z*a^2 ∈ Set.Icc (0:ℝ) 1 :=
    ⟨mul_nonneg hz.1 (sq_nonneg _), mul_le_one₀ hz.2 (sq_nonneg _) (pow_le_one₀ ha.1 ha.2)⟩
  have b (a : ℝ) (ha : a ∈ Set.Icc (0:ℝ) 1) := blend_bounds (ht a ha)
    (transverse a ha) (axial a ha)
  have weight (a : ℝ) (ha : a ∈ Set.Icc (0:ℝ) 1) : 0 ≤ 2*z*a :=
    mul_nonneg (mul_nonneg (by norm_num) hz.1) ha.1
  have wi : IntervalIntegrable (fun a : ℝ => 2*z*a) volume 0 1 :=
    (continuous_const.mul continuous_id).intervalIntegrable _ _
  have area : (∫ a in (0:ℝ)..1, 2*z*a) = z := by
    have h := early_linear z 1 0
    simpa [early] using h
  have lo := blend_int z hf hg
  have hi := blend_int z hu hv
  unfold earlyMoved
  constructor
  · exact intervalIntegral.integral_mono_on zero_le_one lo hi fun a ha =>
      mul_le_mul_of_nonneg_left (b a ha).1 (weight a ha)
  · have err := wi.mul_const (3*A^2*δ)
    have cmp := intervalIntegral.integral_mono_on zero_le_one hi (lo.add err) (fun a ha => by
      rw [← mul_add]
      exact mul_le_mul_of_nonneg_left (b a ha).2 (weight a ha))
    rw [intervalIntegral.integral_add lo err, intervalIntegral.integral_mul_const, area] at cmp
    exact cmp

/-- With t = z u², use a − b u on both transverse axes and c on
the displaced axis for the earlier source. The first summand is the
stationary primitive. The second replaces only the earlier contribution. -/
theorem early_moved_linear (z a b c : ℝ) :
    earlyMoved z (fun u => a - b*u) (fun _ => c) =
      z * (a^3 - 2*a^2*b + 3/2*a*b^2 - 2/5*b^3) +
        2*z^2*((c*a^2 - a^3)/4 + (3*a^2 - 2*c*a)*b/5 + (c - 3*a)*b^2/6 + b^3/7) := by
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (0:ℝ)) (b := 1)
    (f := fun u => 2*z^2*((c*a^2 - a^3)*u^4/4 + (3*a^2 - 2*c*a)*b*u^5/5 +
      (c - 3*a)*b^2*u^6/6 + b^3*u^7/7))
    (f' := fun u => 2*z*u * blend (z*u^2) (a-b*u) c - 2*z*u*(a-b*u)^3)
    (fun u _ => by
      have g := ((((hasDerivAt_pow 4 u).const_mul (c*a^2-a^3)).div_const 4).add
        (((hasDerivAt_pow 5 u).const_mul ((3*a^2-2*c*a)*b)).div_const 5)).add
        (((hasDerivAt_pow 6 u).const_mul ((c-3*a)*b^2)).div_const 6)
      convert ((g.add (((hasDerivAt_pow 7 u).const_mul (b^3)).div_const 7)).const_mul
        (2*z^2)) using 1
      norm_num [blend]
      ring)
    ((blend_int z (continuousOn_const.sub (continuousOn_const.mul continuousOn_id))
      continuousOn_const).sub (((continuous_const.mul continuous_id).mul
        ((continuous_const.sub (continuous_const.mul continuous_id)).pow 3)).intervalIntegrable _ _))
  have f : Continuous (fun u : ℝ => a-b*u) := continuous_const.sub (continuous_const.mul continuous_id)
  have g : Continuous (fun u : ℝ => 2*z*u*(a-b*u)^3) :=
    (continuous_const.mul continuous_id).mul (f.pow 3)
  have main := blend_int z f.continuousOn (continuousOn_const (c := c))
  dsimp only at h
  rw [intervalIntegral.integral_sub main (g.intervalIntegrable 0 1)] at h
  rw [← early_linear, early, earlyMoved]
  linarith only [h]

/-- In the 20 ms quarter-period example, changing the old matched
total by a tick changes the sign. The premise encloses the two numerical
estimates of the debit. In this box one zmol contributes one µM. -/
theorem quarter_decisions {s : ℝ}
    (hs : s ∈ Set.Icc 0.407408499989914980386431 0.407408499989914980386940) :
    let offer (k : ℕ) := PeriodicContact.peerOffer 1
      (4795509444326931/2^53 - (1/8 - 8/2^56) - s) (k / 2^56) 0
    offer 3 < 0 ∧ 0 < offer 2 ∧ offer 2 - offer 3 = 1/2^56 := by
  dsimp only [PeriodicContact.peerOffer]
  norm_num
  constructor <;> linarith only [hs.1, hs.2]

/-- For that enclosure no single multiple of four ticks suffices.
The high and low words of the independent 128-subdivision estimate do
suffice if the low word is compared last. All quantities here use ticks. -/
theorem quarter_precision {s : ℝ}
    (hs : s ∈ Set.Icc 0.407408499989914980386431 0.407408499989914980386940) :
    let cutoff (k : ℕ) : ℝ := 2^56 * PeriodicContact.peerOffer 1
      (4795509444326931/2^53 - (1/8 - 8/2^56)) (k / 2^56) 0
    (¬ ∃ j : ℕ, cutoff 3 ≤ ((4*j : ℕ) : ℝ) ∧ ((4*j : ℕ) : ℝ) < cutoff 2) ∧
      ∀ n : ℕ, 2^56*s < n ↔ 711963330273775 / 2^49 < (n : ℝ) - 29356876299874460 := by
  have hp : 0 ≤ 2^56*s := by linarith only [hs.1]
  have hm : ⌊2^56*s⌋₊ = 29356876299874461 := by
    rw [Nat.floor_eq_iff hp]
    norm_num
    constructor <;> linarith only [hs.1, hs.2]
  constructor
  · rintro ⟨j, h⟩
    have both := (PeriodicOffer.coarse_word hp 4).mp
    have hdiv : 4 ∣ ⌊2^56*s⌋₊ := by
      apply both
      refine ⟨j, (PeriodicOffer.adjacent_tests hp _).mpr ?_⟩
      rw [hm]
      norm_num [PeriodicContact.peerOffer] at h ⊢
      exact h
    rw [hm] at hdiv
    exact (by decide : ¬ 4 ∣ 29356876299874461) hdiv
  · intro n
    rw [lt_sub_iff_add_lt]
    apply (PeriodicOffer.adjacent_tests hp _).mpr _ n
    rw [hm]
    norm_num

end
end CellsProofs.Tissue.PeriodicMotion

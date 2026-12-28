import CellsProofs.Tissue.PeriodicOffer
import CellsProofs.Tissue.PeriodicOverlap

/-! # What limits the sign of a short-lag offer?

Keep the time integral, a finite rule on exact nodes, the same rule on
stored nodes, and the engine debit distinct. Each is a concentration. The
rule can list the two lags separately even when they share a width. The
integral enclosure is an input, independent of the sampled rule. -/

namespace CellsProofs.Tissue.PeriodicQuadrature

open MeasureTheory PeriodicOverlap PeriodicOffer
noncomputable section

private theorem one_side (x y : ℝ) : overlap x - overlap y ≤ |x - y| := by
  have h : |y - ↑(round y)| ≤ |x - y| + |x - ↑(round x)| := by
    refine (round_le y (round x)).trans ?_
    rw [abs_sub_comm x y]
    exact abs_sub_le _ _ _
  rw [complement, complement]
  have nn := abs_nonneg (x - y)
  have e := le_max_left (0 : ℝ) (1/8 - |y - round y|)
  have f := le_max_right (0 : ℝ) (1/8 - |y - round y|)
  rcases le_total 0 (1/8 - |x - round x|) with a | a
  · rw [max_eq_right a]
    linarith
  · rw [max_eq_left a]
    linarith

/-- Translating either interval by δ changes their unnormalized
overlap by at most |δ|, even when the nearest image changes. -/
theorem overlap_change (x y : ℝ) : |overlap x - overlap y| ≤ |x - y| := by
  have h := one_side y x
  rw [abs_sub_comm y x] at h
  exact abs_le.mpr ⟨by linarith, one_side x y⟩

private theorem overlap_bound (x : ℝ) : |overlap x| ≤ 7/8 := by
  rw [complement]
  have hb : max 0 (1/8 - |x - round x|) ≤ 1/8 :=
    max_le (by norm_num) (by linarith [abs_nonneg (x - round x)])
  exact abs_le.mpr (by constructor <;> linarith [le_max_left (0:ℝ) (1/8 - |x - round x|)])

private theorem overlap_int (μ : Measure ℝ) [IsFiniteMeasure μ] (d b : ℝ) :
    Integrable (fun u => overlap (d + b*u)) μ := by
  have h : LipschitzWith 1 overlap := by
    apply lipschitzWith_iff_dist_le_mul.mpr
    intro x y
    simpa [Real.dist_eq] using overlap_change x y
  have hc : Continuous (fun u => d + b*u) :=
    continuous_const.add (continuous_const.mul continuous_id)
  exact (integrable_const (7/8 : ℝ)).mono' (h.continuous.comp hc).aestronglyMeasurable
    (Filter.Eventually.of_forall fun u => by simpa using overlap_bound (d + b*u))

/-- The displacement is d + b u. For the heat kernel, u has density
exp(−u²)/√π and b = 2√(D t) in periods. Each axis has a width-squared
normalization because both deposit and read average over the interval. -/
def axis (μ : Measure ℝ) (d b : ℝ) : ℝ :=
  (∫ u, overlap (d + b * u) ∂μ) / (7/8 : ℝ)^2

theorem axis_bound (μ : Measure ℝ) [IsProbabilityMeasure μ] (d b : ℝ) :
    |axis μ d b| ≤ 8/7 := by
  have h : |∫ u, overlap (d + b * u) ∂μ| ≤ ∫ _ : ℝ, (7/8 : ℝ) ∂μ := by
    exact abs_integral_le_integral_abs.trans
      (integral_mono (overlap_int μ d b).abs (integrable_const _)
        fun u => overlap_bound (d + b*u))
  simp only [integral_const, measureReal_univ_eq_one, one_smul] at h
  rw [axis, abs_div, abs_of_pos (by norm_num : 0 < (7/8 : ℝ)^2)]
  exact (div_le_div_of_nonneg_right h (by norm_num : (0 : ℝ) ≤ (7/8)^2)).trans (by norm_num)

/-- The same underlying displacement can be used at both widths.
The first absolute moment supplies an explicit sensitivity constant. -/
theorem axis_change {μ : Measure ℝ} [IsFiniteMeasure μ] (d b c : ℝ)
    (mom : Integrable (fun u : ℝ => |u|) μ) :
    |axis μ d b - axis μ d c| ≤
      |b - c| * (∫ u, |u| ∂μ) / (7/8 : ℝ)^2 := by
  rw [axis, axis, ← sub_div, abs_div, abs_of_pos (by norm_num : 0 < (7/8 : ℝ)^2),
    ← integral_sub (overlap_int μ d b) (overlap_int μ d c), ← integral_const_mul]
  refine div_le_div_of_nonneg_right (abs_integral_le_integral_abs.trans
    (integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
      (mom.const_mul _) (Filter.Eventually.of_forall fun u => ?_))) (by norm_num)
  simpa only [add_sub_add_left_eq_sub, ← sub_mul, abs_mul] using
    overlap_change (d + b * u) (d + c * u)

private theorem mul_change {a b c d A B C D : ℝ} (ha : |a| ≤ A) (hd : |d| ≤ D)
    (hx : |a - c| ≤ B) (hy : |b - d| ≤ C) : |a*b - c*d| ≤ A*C + B*D := by
  rw [show a*b - c*d = a*(b-d) + (a-c)*d by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul ha hy (abs_nonneg _) ((abs_nonneg _).trans ha))
    (mul_le_mul hx hd (abs_nonneg _) ((abs_nonneg _).trans hx))

/-- The relative displacement is along a single axis. The other two
factors have zero displacement, but the same perturbed width. -/
def kernel (μ : Measure ℝ) (d b : ℝ) : ℝ := (axis μ 0 b)^2 * axis μ d b

theorem kernel_bound (μ : Measure ℝ) [IsProbabilityMeasure μ] (d b : ℝ) :
    |kernel μ d b| ≤ (8/7)^3 := by
  rw [kernel, abs_mul, abs_pow, pow_succ (8/7 : ℝ) 2]
  exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) (axis_bound μ 0 b) 2)
    (axis_bound μ d b) (abs_nonneg _) (sq_nonneg _)

theorem kernel_change {μ : Measure ℝ} [IsProbabilityMeasure μ] (d b c : ℝ)
    (mom : Integrable (fun u : ℝ => |u|) μ) :
    |kernel μ d b - kernel μ d c| ≤
      3*(8/7)^2 * (|b - c| * (∫ u, |u| ∂μ) / (7/8 : ℝ)^2) := by
  have h := axis_change 0 b c mom
  have hh := mul_change (axis_bound μ 0 b) (axis_bound μ 0 c) h h
  have bound : |axis μ 0 b * axis μ 0 b| ≤ (8/7)^2 := by
    rw [← sq, abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (axis_bound μ 0 b) 2
  unfold kernel
  rw [sq, sq]
  exact (mul_change bound (axis_bound μ d c) hh (axis_change d b c mom)).trans (by
    apply le_of_eq
    ring)

variable {ι : Type*}

/-- Each lag contributes one term at each node. Scale the weights by
the withdrawal to give the answer in concentration units. -/
def rule (μ : Measure ℝ) (s : Finset ι) (d b w : ι → ℝ) : ℝ :=
  ∑ i ∈ s, w i * kernel μ (d i) (b i)

/-- A changed weight contributes even if its node has the exact width.
A changed width contributes even if its weight was exact. -/
theorem table_bound {μ : Measure ℝ} [IsProbabilityMeasure μ]
    (mom : Integrable (fun u : ℝ => |u|) μ) (s : Finset ι) (d b w B W : ι → ℝ) :
    |rule μ s d B W - rule μ s d b w| ≤
      ∑ i ∈ s, (|W i| * (3*(8/7)^2 * (|B i - b i| * (∫ u, |u| ∂μ) / (7/8 : ℝ)^2))
        + |W i - w i| * (8/7)^3) := by
  rw [rule, rule, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  exact mul_change le_rfl (kernel_bound μ _ _) le_rfl (kernel_change _ _ _ mom)

/-! ## Accuracy of the time integration -/

/-- For one time panel, use a reference integrand g that the *exact*
rule integrates exactly. For instance g may be a polynomial within its
exactness degree. Bound the residual f − g on the panel and at the
nodes. The node equation for g and the mass equation are assumptions.
Neither is imposed on the rounded table. -/
theorem panel_error (ν : Measure ℝ) [IsFiniteMeasure ν] (s : Finset ι)
    (x w : ι → ℝ) (f g : ℝ → ℝ) (δ : ℝ)
    (hf : Integrable f ν) (hg : Integrable g ν)
    (weights : ∀ i ∈ s, 0 ≤ w i) (mass : ∑ i ∈ s, w i = ν.real Set.univ)
    (exact_g : ∑ i ∈ s, w i * g (x i) = ∫ u, g u ∂ν)
    (on_panel : ∀ᵐ u ∂ν, |f u - g u| ≤ δ)
    (at_nodes : ∀ i ∈ s, |f (x i) - g (x i)| ≤ δ) :
    |(∑ i ∈ s, w i * f (x i)) - ∫ u, f u ∂ν| ≤ 2 * ν.real Set.univ * δ := by
  have hint : |(∫ u, f u ∂ν) - ∫ u, g u ∂ν| ≤ ν.real Set.univ * δ := by
    rw [← integral_sub hf hg, ← smul_eq_mul, ← integral_const]
    exact abs_integral_le_integral_abs.trans
      (integral_mono_ae (hf.sub hg).abs (integrable_const δ) on_panel)
  have hsum : |(∑ i ∈ s, w i * f (x i)) - ∫ u, g u ∂ν| ≤ ν.real Set.univ * δ := by
    rw [← exact_g, ← Finset.sum_sub_distrib, ← mass, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
    rw [← mul_sub, abs_mul, abs_of_nonneg (weights i hi)]
    exact mul_le_mul_of_nonneg_left (at_nodes i hi) (weights i hi)
  rw [abs_sub_comm] at hint
  exact (abs_sub_le _ _ _).trans ((add_le_add hsum hint).trans (by apply le_of_eq; ring))

/-- Signed decomposition. In order, I is the time integral, Q the
exact rule, S the exact sum on the stored table, and E the final debit.
Keeping signs allows for either reinforcement or cancellation. -/
theorem error_split (I Q S E : ℝ) : E - I = (Q - I) + (S - Q) + (E - S) := by ring

/-- A sufficient test even when only magnitudes are known. Include any
error in subtracting the debit from the cutoff in the last budget. -/
theorem offer_sign {I Q S cut y a b c : ℝ}
    (time : |Q - I| ≤ a) (table : |S - Q| ≤ b) (finish : |y - (cut - S)| ≤ c) :
    (a + b + c < y → 0 < cut - I) ∧ (y ≤ -(a + b + c) → cut - I ≤ 0) := by
  rw [abs_sub_comm] at time table
  exact certified_sign ((abs_sub_le _ _ _).trans (add_le_add time table)) finish

/-- The 20 ms half-period history has cutoff 29113400949467104 ticks.
The intervals below are numerical inputs in µM. At 40/12 nodes the
time rule alone loses the positive offer. Even using the true integral
in place of that rule, adding just the table error loses it again. -/
theorem half_coarse {I Q S : ℝ}
    (hi : I ∈ Set.Icc 0.404029600740528404312402 0.404029600740528404312940)
    (hq : Q ∈ Set.Icc 0.404029600740528405333279 0.404029600740528405333280)
    (hs : S ∈ Set.Icc 0.404029600740528406928451 0.404029600740528406928452) :
    let cut : ℝ := 29113400949467104 / 2^56
    I < cut ∧ cut < Q ∧ cut < I + (S - Q) ∧ cut < S := by
  dsimp only
  exact ⟨by linarith only [hi.2], by linarith only [hq.1],
    by linarith only [hi.1, hs.1, hq.2], by linarith only [hs.1]⟩

/-- Common bounds at 80/24 and 160/48. The exact rule has the correct
sign. The stored table crosses the cutoff before the final computation.
A last error smaller than 10⁻²⁷ µM cannot restore this decision. -/
theorem half_fine {I Q S E : ℝ}
    (hi : I ∈ Set.Icc 0.404029600740528404312402 0.404029600740528404312940)
    (hq : Q ∈ Set.Icc 0.404029600740528404312742 0.404029600740528404312744)
    (hs : S ∈ Set.Icc 0.404029600740528405899461 0.404029600740528408447587)
    (he : |E - S| ≤ 1 / 10^27) :
    let cut : ℝ := 29113400949467104 / 2^56
    I < cut ∧ Q < cut ∧ cut < S ∧ cut < E := by
  dsimp only
  exact ⟨by linarith only [hi.2], by linarith only [hq.2], by linarith only [hs.1],
    by linarith only [hs.1, (abs_le.mp he).1]⟩

/-- Both adjacent decisions hold for every triple of intermediate values
allowed by the three error bounds exactly when the computed debit E has
enough room on each side. Equality is safe at the lower cutoff only.
Necessity concerns the independent bounds as information. No assumption
about the statistical independence of the errors is needed. -/
theorem adjacent_budget {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (lo hi E : ℝ) :
    (∀ I Q S : ℝ, |Q - I| ≤ a → |S - Q| ≤ b → |E - S| ≤ c → lo ≤ I ∧ I < hi) ↔
      a + b + c ≤ E - lo ∧ a + b + c < hi - E := by
  constructor
  · intro h
    have low := (h (E - c - b - a) (E - c - b) (E - c)
      (by rw [sub_sub_cancel, abs_of_nonneg ha])
      (by rw [sub_sub_cancel, abs_of_nonneg hb])
      (by rw [sub_sub_cancel, abs_of_nonneg hc])).1
    have high := (h (E + c + b + a) (E + c + b) (E + c)
      (by rw [abs_sub_comm, add_sub_cancel_left, abs_of_nonneg ha])
      (by rw [abs_sub_comm, add_sub_cancel_left, abs_of_nonneg hb])
      (by rw [abs_sub_comm, add_sub_cancel_left, abs_of_nonneg hc])).2
    exact ⟨by linarith only [low], by linarith only [high]⟩
  · rintro ⟨low, high⟩ I Q S ht hw he
    have finish (x : ℝ) : |(x - E) - (x - S)| ≤ c := by
      rw [sub_sub_sub_cancel_left, abs_sub_comm]
      exact he
    have l := (offer_sign ht hw (finish lo)).2 (by linarith only [low])
    have u := (offer_sign ht hw (finish hi)).1 high
    exact ⟨sub_nonpos.mp l, sub_pos.mp u⟩

end
end CellsProofs.Tissue.PeriodicQuadrature

import CellsProofs.Tissue.TubeTransport

/-! # What a phase volume measurement identifies (FR-67)

Orient a pipe downwards. Observe the net downward rate of a single
phase in [lo, hi] and bound the absolute whole-pipe net rate by δ.
Use the same cross-section, volume units and time interval throughout.
There is no assumption that either phase moves in only one direction.
-/

namespace CellsProofs.Tissue.TubeObserved

/-- The four nonnegative gross rates are down and up for the observed
phase, then down and up for the rest of the liquid. -/
def compatible (lo hi δ u v : ℝ) : Prop :=
  ∃ a b c d : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ 0 ≤ c ∧ 0 ≤ d ∧
    lo ≤ a - b ∧ a - b ≤ hi ∧ u = a + c ∧ v = b + d ∧ |u - v| ≤ δ

/-- Exact identification region. For sufficiency, let the observed
phase descend at the lower limit with zero return. -/
theorem region {lo hi δ : ℝ} (hl : 0 ≤ lo) (hh : lo ≤ hi) (u v : ℝ) :
    compatible lo hi δ u v ↔ lo ≤ u ∧ 0 ≤ v ∧ |u - v| ≤ δ := by
  constructor
  · rintro ⟨a, b, c, d, _, hb, hc, hd, low, _, hu, hv, net⟩
    exact ⟨by linarith, by linarith, net⟩
  · rintro ⟨hu, hv, net⟩
    exact ⟨lo, 0, u - lo, v, hl, le_rfl, sub_nonneg.mpr hu, hv,
      by simp, by simpa using hh, by ring, by simp, net⟩

/-- At fixed measured phase net m and zero total net, the common
exchange is m plus both unmeasured returns. -/
theorem common_exchange {a b c d m : ℝ} (phase : a - b = m)
    (balance : a + c = b + d) :
    min (a + c) (b + d) = m + b + c := by
  rw [min_eq_left balance.le]
  linarith

/-- Sharp range for the symmetric exchange in
`TubeTransport.counterflow_packet`. Even an exact phase measurement
leaves the upper end unbounded. -/
theorem exchange_range {lo hi δ : ℝ} (hd : 0 ≤ δ) (hl : δ ≤ lo)
    (hh : lo ≤ hi) (q : ℝ) :
    (∃ u v : ℝ, compatible lo hi δ u v ∧ min u v = q) ↔ lo - δ ≤ q := by
  constructor
  · rintro ⟨u, v, ok, rfl⟩
    obtain ⟨hu, _, hnet⟩ := (region (hd.trans hl) hh u v).mp ok
    have upper := (abs_le.mp hnet).2
    exact le_min (by linarith) (by linarith)
  · intro hq
    refine ⟨q + δ, q, (region (hd.trans hl) hh _ _).mpr ?_, min_eq_right (by linarith)⟩
    exact ⟨by linarith, by linarith, abs_le.mpr ⟨by linarith, by linarith⟩⟩

/-- Check both old stocks. These inequalities are necessary and
sufficient for *some* compatible pair to meet the cap. -/
theorem possible_reserve {lo hi δ h : ℝ} (hd : 0 ≤ δ) (hl : δ ≤ lo)
    (hh : lo ≤ hi) (ht : 0 ≤ h) (cap top bottom : ℝ) :
    (∃ u v : ℝ, compatible lo hi δ u v ∧ h*u ≤ cap*top ∧ h*v ≤ cap*bottom) ↔
      h*lo ≤ cap*top ∧ h*(lo - δ) ≤ cap*bottom := by
  constructor
  · rintro ⟨u, v, ok, hu, hv⟩
    obtain ⟨low, _, net⟩ := (region (hd.trans hl) hh _ _).mp ok
    have upper := (abs_le.mp net).2
    exact ⟨(mul_le_mul_of_nonneg_left low ht).trans hu,
      (mul_le_mul_of_nonneg_left (show lo - δ ≤ v by linarith) ht).trans hv⟩
  · rintro ⟨hu, hv⟩
    exact ⟨lo, lo - δ, (region (hd.trans hl) hh _ _).mpr
      ⟨le_rfl, sub_nonneg.mpr hl, abs_le.mpr ⟨by linarith, by linarith⟩⟩, hu, hv⟩

/-- An exact phase rate with exact zero net cannot guarantee either
reserve. For any finite budgets, some compatible pair exceeds both. -/
theorem unbounded {m h : ℝ} (hm : 0 ≤ m) (ht : 0 < h) (top bottom : ℝ) :
    ∃ u v : ℝ, compatible m m 0 u v ∧ top < h*u ∧ bottom < h*v := by
  let r := max m (max top bottom / h) + 1
  have high : max top bottom / h < r :=
    (le_max_right m _).trans_lt (lt_add_one _)
  have large : max top bottom < h*r := by
    rw [mul_comm]
    exact (div_lt_iff₀ ht).mp high
  have low : m ≤ r := (le_max_left m _).trans (lt_add_one _).le
  exact ⟨r, r, (region hm le_rfl _ _).mpr ⟨low, hm.trans low, by simp⟩,
    (le_max_left _ _).trans_lt large, (le_max_right _ _).trans_lt large⟩

end CellsProofs.Tissue.TubeObserved

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! # Can a proposed passive withdrawal preserve concentration? (FR-67)

One mixed donor without inflow or conversion. The target c is the starting
concentration used by the comparison. For a proposed positive volume w (pL)
and reported r (µM), z = r*w and the goal g = c*w are in amol. Work over
the reals. Float spacing, rounding and any error bounds enter as hypotheses.
-/

namespace CellsProofs.Tissue.TubeGuard

/-- Symmetric relative tolerance with no absolute floor. -/
def Meets (τ c r : ℝ) : Prop := |r - c| ≤ τ * max r c

/-- The two sides of the tolerance in amount units. -/
def Window (τ g z : ℝ) : Prop := (1 - τ) * g ≤ z ∧ (1 - τ) * z ≤ g

/-- The exact condition scales by the prospective volume, including for a
zero target. At zero only the zero reading can pass for tolerance below one. -/
theorem amount_iff {τ w c r : ℝ} (hτ : 0 ≤ τ) (hw : 0 < w)
    (hc : 0 ≤ c) (hr : 0 ≤ r) :
    Meets τ c r ↔ Window τ (c*w) (r*w) := by
  unfold Meets Window
  rw [← mul_assoc, ← mul_assoc, mul_le_mul_iff_of_pos_right hw, mul_le_mul_iff_of_pos_right hw]
  rcases le_total r c with h | h
  · rw [max_eq_right h, abs_of_nonpos (sub_nonpos.mpr h)]
    have hmul := mul_nonneg hτ hr
    constructor
    · intro h₁
      exact ⟨by linarith, by linarith⟩
    · rintro ⟨h₁, -⟩
      linarith
  · rw [max_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
    have hmul := mul_nonneg hτ hc
    constructor
    · intro h₁
      exact ⟨by linarith, by linarith⟩
    · rintro ⟨-, h₁⟩
      linarith

/-- Every value in the enclosure passes exactly when both extreme
requirements hold. The enclosure can incorporate several rounding errors. -/
theorem all_pass_iff {τ g a b : ℝ} (small : τ < 1) (order : a ≤ b) :
    (∀ z, a ≤ z → z ≤ b → Window τ g z) ↔ (1-τ)*g ≤ a ∧ (1-τ)*b ≤ g := by
  constructor
  · intro h
    exact ⟨(h a le_rfl order).1, (h b order le_rfl).2⟩
  · rintro ⟨h₁, h₂⟩ z h₃ h₄
    exact ⟨h₁.trans h₃, (mul_le_mul_of_nonneg_left h₄ (sub_nonneg.mpr small.le)).trans h₂⟩

/-- Only a strict separation forces rejection on the enclosure alone.
If it overlaps the window, some real value passes. That value need not
lie on a floating-point grid. -/
theorem all_fail_iff {τ g a b : ℝ} (hτ : 0 ≤ τ) (small : τ < 1)
    (hg : 0 ≤ g) (order : a ≤ b) :
    (∀ z, a ≤ z → z ≤ b → ¬ Window τ g z) ↔ b < (1-τ)*g ∨ g < (1-τ)*a := by
  have hd := sub_nonneg.mpr small.le
  constructor
  · intro h
    by_contra! hn
    obtain ⟨lo, hi⟩ := hn
    rcases le_total ((1-τ)*g) a with h₁ | h₁
    · exact h a le_rfl order ⟨h₁, hi⟩
    · have h₂ := mul_le_of_le_one_left hg (sub_le_self 1 hτ)
      exact h _ h₁ lo ⟨le_rfl, (mul_le_mul_of_nonneg_left h₂ hd).trans h₂⟩
  · rintro (lo | hi) z az zb ⟨left, right⟩
    · exact (not_le.mpr lo) (left.trans zb)
    · exact (not_le.mpr hi) ((mul_le_mul_of_nonneg_left az hd).trans right)

/-- From proposed remainder m to stored stock x and then to reported r.
The first allowance can be zero for exact packet settlement. -/
theorem readout_enclosure {m x w r α β : ℝ} (hβ : 0 ≤ β)
    (stock : |x-m| ≤ α*m) (division : |r*w-x| ≤ β*x) :
    |r*w-m| ≤ (α+β+α*β)*m := by
  have upper : x ≤ m + α*m := by linarith [(abs_le.mp stock).2]
  have scaled := mul_le_mul_of_nonneg_left upper hβ
  linarith only [abs_sub_le (r*w) x m, division, stock, scaled]

/-- Let A be the old stock, P the sum of the proposed outward packets,
and E the error allowance in amol on the reported concentration times w.
Too much *or too little* solute can make a tolerance miss unavoidable.
The allowance includes its endpoints, so the two rejection tests are strict. -/
theorem forced_debit_iff {τ w c E : ℝ} (hτ : 0 ≤ τ) (small : τ < 1)
    (hw : 0 < w) (hc : 0 ≤ c) (hE : 0 ≤ E) (A P : ℝ) :
    (∀ z, |z-(A-P)| ≤ E → ¬ Window τ (c*w) z) ↔
    A+E-(1-τ)*(c*w) < P ∨ P < A-E-(c*w)/(1-τ) := by
  have bounds (z : ℝ) : |z-(A-P)| ≤ E ↔ A-P-E ≤ z ∧ z ≤ A-P+E := by
    rw [abs_le]
    constructor <;> rintro ⟨h, k⟩ <;> constructor <;> linarith
  simp only [bounds, and_imp]
  rw [all_fail_iff hτ small (mul_nonneg hc hw.le) (by linarith : A-P-E ≤ A-P+E)]
  have upper : P < A-E-(c*w)/(1-τ) ↔ c*w < (1-τ)*(A-P-E) := by
    rw [lt_sub_comm, div_lt_iff₀ (sub_pos.mpr small)]
    constructor <;> intro h <;> linarith
  rw [upper]
  exact or_congr (by constructor <;> intro h <;> linarith) Iff.rfl

/-- Around one pair of adjacent grid marks a and b, the rounded amount
y cannot lie in the gap and is at least as close to x as either mark.
The caller supplies the tie rule, e.g. b has an even low bit. -/
structure Nearest (x y a b : ℝ) (right : Prop) : Prop where
  order : a < b
  gap : y ≤ a ∨ b ≤ y
  nearLeft : |x-y| ≤ |x-a|
  nearRight : |x-y| ≤ |x-b|
  tie : 2*x = a+b → (b ≤ y ↔ right)

/-- An adjacent pair's midpoint decides which side the rounded value
occupies. At equality the tie rule is essential. -/
theorem midpoint_iff {x y a b : ℝ} {right : Prop} (h : Nearest x y a b right) :
    b ≤ y ↔ a+b < 2*x ∨ (2*x = a+b ∧ right) := by
  have ab := h.order
  rcases lt_trichotomy (2*x) (a+b) with small | tie | large
  · have hl := h.nearLeft
    by_cases hy : b ≤ y
    · have closer : |x-a| < -(x-y) := abs_lt.mpr ⟨by linarith, by linarith⟩
      exact False.elim ((not_le.mpr closer) ((neg_le_abs (x-y)).trans hl))
    · simp [hy, small.le, small.ne]
  · simpa [tie] using h.tie tie
  · have hr := h.nearRight
    rcases h.gap with hy | hy
    · have closer : |x-b| < x-y := abs_lt.mpr ⟨by linarith, by linarith⟩
      exact False.elim ((not_le.mpr closer) ((le_abs_self _).trans hr))
    · simp [hy, large]

/-- Test the proposed amount x without forming the final concentration.
The neighbors straddle each edge of the tolerance. After scaling by the
positive volume, rounding the quotient is a nearest-grid decision in
amol. Each tie flag selects the larger of its two adjacent words. -/
theorem guard_iff {τ w c r x prev lo hi next : ℝ} {takeLo takeNext : Prop}
    (hτ : 0 ≤ τ) (small : τ < 1) (hw : 0 < w) (hc : 0 ≤ c) (hr : 0 ≤ r)
    (lower : prev < (1-τ)*c ∧ (1-τ)*c ≤ lo)
    (upper : (1-τ)*hi ≤ c ∧ c < (1-τ)*next)
    (left : Nearest x (r*w) (prev*w) (lo*w) takeLo)
    (right : Nearest x (r*w) (hi*w) (next*w) takeNext) :
    Meets τ c r ↔
      ((prev+lo)*w < 2*x ∨ (2*x = (prev+lo)*w ∧ takeLo)) ∧
      ¬ ((hi+next)*w < 2*x ∨ (2*x = (hi+next)*w ∧ takeNext)) := by
  rw [add_mul, add_mul, ← midpoint_iff left, ← midpoint_iff right, amount_iff hτ hw hc hr]
  unfold Window
  rw [← mul_assoc, ← mul_assoc]
  have hd := sub_nonneg.mpr small.le
  constructor
  · rintro ⟨ha, hb⟩
    constructor
    · exact left.gap.resolve_left (not_le.mpr ((mul_lt_mul_of_pos_right lower.1 hw).trans_le ha))
    · intro h
      have hn := mul_le_mul_of_nonneg_left ((mul_le_mul_iff_of_pos_right hw).mp h) hd
      exact (not_le.mpr (mul_lt_mul_of_pos_right upper.2 hw))
        ((mul_le_mul_of_nonneg_right hn hw.le).trans hb)
  · rintro ⟨ha, hb⟩
    have rh := (mul_le_mul_iff_of_pos_right hw).mp (right.gap.resolve_right hb)
    exact ⟨(mul_le_mul_of_nonneg_right lower.2 hw.le).trans ha,
      mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left rh hd).trans upper.1) hw.le⟩

/-- Two parallel-outlet examples at c = 1 µM. Each small rate is below
half a spacing at the large rate. Keeping the stock exactly puts A on
the lower midpoint and B above it. Rounding the stock to its indicated
grid point puts A above the midpoint and B below. The lower neighbor
is even. The tolerance is the represented binary64 value of 2e-13. -/
theorem lower_cut_examples :
    let τ : ℝ := 3961408125713217 / 2^94
    let prev : ℝ := 1 - 1802 / 2^53
    let lo : ℝ := 1 - 1801 / 2^53
    let v : ℝ := 3 / 2^14
    let w : ℝ := 5 / 2^15
    let smallA := v * (3603 / 2^54)
    let smallB := w * (3603 / 2^54) - 1 / 2^70
    let a := v - 1351 / 2^65
    let b := w - 1126 / 2^65
    prev < 1-τ ∧ 1-τ ≤ lo ∧
    0 < smallA ∧ smallA < 1/2^54 ∧ 0 < smallB ∧ smallB < 1/2^54 ∧
    |a-(v-smallA)| < 1/2^66 ∧ |b-(w-smallB)| < 1/2^66 ∧
    2*(v-smallA) = (prev+lo)*v ∧ (prev+lo)*v < 2*a ∧
    2*b < (prev+lo)*w ∧ (prev+lo)*w < 2*(w-smallB) := by
  norm_num [abs_lt]

end CellsProofs.Tissue.TubeGuard

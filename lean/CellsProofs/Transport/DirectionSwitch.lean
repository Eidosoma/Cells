import CellsProofs.Transport.SwitchSquare
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! # The direction table at fixed occupancy

Use (conformation, direction) in order 00, 10, 11, 01. Unlike the
conformational table, both mark rates are independent of conformation.
The two marks book −a and −d in units of k_B T. At this fixed bound count
w is the base log-weight difference and a, b, c, d are L00, L01, L10, L11.
The results concern exact reals. Finite precision checks are separate.
-/

namespace CellsProofs.Transport.DirectionSwitch

open CellsProofs.Transport.SwitchRing

noncomputable section

/-- Redraw at direction 0, entry, reversed redraw at direction 1, exit. -/
def heat (w a b c d : ℝ) := (w + (c - a)) + (-a) + -(w + (d - b)) + (-d)

/-- The reported heat uses the two signed diagonal entries, even
if their sum is only approximately zero. -/
theorem heat_identity (w a b c d : ℝ) :
    heat w a b c d = (c + b) - 2 * (a + d) := by
  unfold heat
  ring

/-- With reversible diagonal marks a potential for the four edges
exists exactly when the off-diagonal pair cancels. -/
theorem potential_iff (w a b c d : ℝ) (marks : a + d = 0) :
    (∃ x y z : ℝ, x = w + (c - a) ∧ y - x = -a ∧ z - y = -(w + (d - b)) ∧ -z = -d) ↔
      c + b = 0 := by
  rw [SwitchSquare.potential_iff]
  change heat w a b c d = 0 ↔ _
  rw [heat_identity, marks, mul_zero, sub_zero]

/-- Closure makes both redraw decisions identical for every common
draw, including one exactly at the threshold. -/
theorem same_draw (w a b c d draw : ℝ) (marks : a + d = 0) (off : c + b = 0) :
    draw < refresh (w + (c - a)) ↔ draw < refresh (w + (d - b)) := by
  rw [show c - a = d - b by linarith]

/-- For complementary log rate ratios the kinetic loop is exactly
the difference of the two redraw gaps, even with imperfect log entries. -/
theorem kinetic_identity (w a b c d logOdds : ℝ) :
    (w + (c - a)) + logOdds + -(w + (d - b)) + -logOdds =
      ((c + b) + heat w a b c d) / 2 := by
  rw [heat_identity]
  ring

/-- Checking both the off-diagonal sum and the booked cycle controls
the kinetic cycle with the same tolerance, without summing two budgets. -/
theorem gap_bound {w a b c d ε : ℝ} (off : |c + b| ≤ ε) (loop : |heat w a b c d| ≤ ε) :
    |(w + (c - a)) - (w + (d - b))| ≤ ε := by
  rw [heat_identity] at loop
  rw [abs_le] at off loop ⊢
  constructor <;> linarith

/-- The exact Gibbs probability has slope at most 1/4. -/
theorem refresh_lipschitz (x y : ℝ) : |refresh x - refresh y| ≤ |x - y| / 4 := by
  let slope (z : ℝ) := Real.exp (-z) / (1 + Real.exp (-z)) ^ 2
  have diff (z : ℝ) : HasDerivAt refresh (slope z) z := by
    have h := (((hasDerivAt_id z).neg.exp).const_add 1).inv
      (by positivity : 1 + Real.exp (-z) ≠ 0)
    convert h using 1
    · funext t
      rw [refresh, IonChannels.stable_sigmoid]
      simp [one_div]
    · simp [slope]
  have bound (z : ℝ) : ‖slope z‖ ≤ 1 / 4 := by
    rw [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ slope z by unfold slope; positivity)]
    unfold slope
    rw [div_le_iff₀ (by positivity)]
    nlinarith [sq_nonneg (Real.exp (-z) - 1)]
  have h := (convex_univ : Convex ℝ (Set.univ : Set ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun z _ => (diff z).hasDerivWithinAt) (fun z _ => bound z)
    (Set.mem_univ y) (Set.mem_univ x)
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at h
  linarith

/-- In particular a 10⁻¹⁰ exact cycle budget gives 2.5 × 10⁻¹¹
on probability, with no guarantee on a draw between the thresholds. -/
theorem probability_bound {w a b c d ε : ℝ} (off : |c + b| ≤ ε)
    (loop : |heat w a b c d| ≤ ε) :
    |refresh (w + (c - a)) - refresh (w + (d - b))| ≤ ε / 4 :=
  (refresh_lipschitz _ _).trans (div_le_div_of_nonneg_right (gap_bound off loop) (by norm_num))

/-- The forward and reverse redraws enter a complete circuit with
opposite signs. A common error in both *forward* gaps is invisible. -/
theorem shared_error (x y entry exit e : ℝ) :
    (x + e) + entry + -(y + e) + exit = x + entry + -y + exit := by ring

/-- Moving an offset from the base to either side of the log difference
preserves the gap. This covers the two encodings used in the CPU check. -/
theorem move_offset (x y w b : ℝ) :
    (w - b) + ((y + b) - x) = w + (y - x) ∧
    (w - b) + (y - (x - b)) = w + (y - x) := by
  constructor <;> ring

/-- At B = 2^54 the next larger binary64 number is B + 4. Given
this spacing, B is strictly nearer to B + log 2 than any competitor. -/
theorem nearest_offset {b z : ℝ} (spacing : z < b ∨ b + 4 ≤ z) :
    |b + Real.log 2 - b| < |b + Real.log 2 - z| := by
  have pos := Real.log_pos (by norm_num : (1 : ℝ) < 2)
  have upper := Real.log_lt_sub_one_of_pos (by norm_num : (0 : ℝ) < 2)
    (by norm_num : (2 : ℝ) ≠ 1)
  rw [abs_of_pos (by linarith : 0 < b + Real.log 2 - b)]
  rcases spacing with h | h
  · rw [abs_of_pos (by linarith : 0 < b + Real.log 2 - z)]
    linarith
  · rw [abs_of_neg (by linarith : b + Real.log 2 - z < 0)]
    linarith

/-- Losing log 2 moves the threshold from two thirds to one half.
The strict draw test disagrees on precisely this half-open interval. -/
theorem lost_gap (draw : ℝ) :
    (draw < refresh (Real.log 2) ∧ ¬draw < refresh 0) ↔
      1 / 2 ≤ draw ∧ draw < 2 / 3 := by
  have aux (z : ℝ) : refresh z = Real.exp z / (Real.exp z + 1) := by
    simpa [bias] using refresh_bias 0 z
  rw [aux, aux, Real.exp_log (by norm_num : (0 : ℝ) < 2), Real.exp_zero, not_lt, and_comm]
  norm_num

/-- For a lost gap of either sign, the draws at 1/2 ± x/8
give the wrong decisions even without a tie. The large-ring replay
uses x = 2⁻³⁰, so the displacement in the draw is 2⁻³³. -/
theorem small_gap_choices {x : ℝ} (hx : 0 < x) (small : x < 2) :
    (refresh (-x) < 1 / 2 - x / 8 ∧ 1 / 2 - x / 8 < refresh 0) ∧
    (refresh 0 < 1 / 2 + x / 8 ∧ 1 / 2 + x / 8 < refresh x) := by
  have pos : refresh x = Real.exp x / (Real.exp x + 1) := by
    simpa [bias] using refresh_bias 0 x
  have hi : 1 / 2 + x / 8 < refresh x := by
    rw [pos, lt_div_iff₀ (by positivity)]
    have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp x) (by linarith : 0 ≤ 4 - x)
    nlinarith [mul_pos hx (sub_pos.mpr small)]
  have flip : refresh (-x) = 1 - refresh x := by
    rw [refresh, IonChannels.stable_sigmoid, neg_neg, pos]
    field_simp
    ring
  have zero : refresh 0 = 1 / 2 := by
    rw [refresh, IonChannels.stable_sigmoid, neg_zero, Real.exp_zero]
    norm_num
  rw [flip, zero]
  exact ⟨⟨by linarith, by linarith⟩, by linarith, hi⟩

/-- Sufficient error budget for *all* reachable counts. Bound errors
in the two weight differences and the log difference separately.
The final term covers multiplication and both additions at this count.
It must be bounded over the whole range to certify a table. -/
theorem uniform_gap_bound {a b c A B C k K gap ea eb ec er : ℝ}
    (lo : 0 ≤ k) (hi : k ≤ K)
    (base : |A - a| ≤ ea) (slope : |B - b| ≤ eb) (shift : |C - c| ≤ ec)
    (eval : |gap - (A + k * B + C)| ≤ er) :
    |gap - (a + k * b + c)| ≤ ea + K * eb + ec + er := by
  have one : |k * (B - b)| ≤ K * eb := by
    rw [abs_mul, abs_of_nonneg lo]
    exact mul_le_mul hi slope (abs_nonneg _) (lo.trans hi)
  rw [abs_le] at base one shift eval ⊢
  constructor <;> linarith

/-- A checked individual log gap certifies the actual decision at any
draw farther from the ideal threshold than a quarter of the gap budget. -/
theorem draw_stable {x y draw ε : ℝ} (gap : |x - y| ≤ ε)
    (margin : ε / 4 < |draw - refresh y|) :
    draw < refresh x ↔ draw < refresh y := by
  have h := (refresh_lipschitz x y).trans (div_le_div_of_nonneg_right gap (by norm_num))
  rw [abs_le] at h
  rw [lt_abs] at margin
  constructor <;> intro h' <;> rcases margin with h₁ | h₂ <;> linarith

end
end CellsProofs.Transport.DirectionSwitch

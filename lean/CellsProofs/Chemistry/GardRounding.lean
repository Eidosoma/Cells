import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

/-! # Reverse heat after a single pair-consistent addition

One moving molecule and one remaining catalyst. The uncatalysed edge
has equal forward and reverse rates. The cached sum includes the moving
molecule's diagonal coefficient d. The residual s-d is used in reverse.
-/

namespace CellsProofs.Chemistry.GardRounding

open Real

/-- A cache underestimate raises the recorded heat. Overshoot reverses
the sign. This statement assumes an exact subtraction and logarithms. -/
theorem sign {d b s : ℝ} (other : 0 ≤ b) (remainder : d ≤ s) :
    let heat := log (1+b) - log (1+(s-d))
    (0 < heat ↔ s < d+b) ∧ (heat < 0 ↔ d+b < s) ∧ (heat = 0 ↔ s = d+b) := by
  have hf : 0 < 1+b := by linarith
  have hr : 0 < 1+(s-d) := by linarith
  dsimp only
  have pos : 0 < log (1+b) - log (1+(s-d)) ↔ s < d+b := by
    rw [sub_pos, log_lt_log_iff hr hf]
    constructor <;> intro h <;> linarith
  have neg : log (1+b) - log (1+(s-d)) < 0 ↔ d+b < s := by
    rw [sub_neg, log_lt_log_iff hf hr]
    constructor <;> intro h <;> linarith
  refine ⟨pos, neg, ?_⟩
  rw [sub_eq_zero, log_injOn_pos.eq_iff hf hr]
  constructor <;> intro h <;> linarith

/-- Two different catalyst loads mapped to one stored row sum cannot
both have zero heat on this edge. -/
theorem collision {d b c s : ℝ} (hb : 0 ≤ b) (hc : 0 ≤ c) (ne : b ≠ c) (hs : d ≤ s) :
    ¬(log (1+b) - log (1+(s-d)) = 0 ∧ log (1+c) - log (1+(s-d)) = 0) := by
  rintro ⟨h, k⟩
  exact ne (by linarith only [(sign hb hs).2.2.mp h, (sign hc hs).2.2.mp k])

end CellsProofs.Chemistry.GardRounding

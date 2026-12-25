import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! The pressure term of a closed M2 membrane is −pV. The pressure p is the
inside-minus-outside pressure in pJ/µm³. At an event, use the volume reached
under the previous pressure. Other parameters and all amounts stay fixed. -/

namespace CellsProofs.Tissue.MembranePressure
noncomputable section

def jump (p q v : ℝ) : ℝ := -(q - p) * v

/-- The energy and the cumulative work change together at an event. -/
theorem event_balance (other work p q v : ℝ) :
    (other - q * v) - (work + jump p q v) = (other - p * v) - work := by
  unfold jump
  ring

/-- A repeated read of the same active pressure adds zero. More generally,
intermediate readings at one geometry telescope. -/
theorem same_geometry (p q r v : ℝ) :
    jump p q v + jump q r v = jump p r v := by
  unfold jump
  ring

/-- Pressure returns to its initial value, but work only cancels at
unchanged volume or if there was no pressure difference. -/
theorem return_work (p q v w : ℝ) :
    jump p q v + jump q p w = (q - p) * (w - v) := by
  unfold jump
  ring

/-- At each row the preceding motion uses p i and the event uses v (i+1).
This decomposition concerns only the pressure contribution to the energy. -/
theorem pressure_history (p v : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ Finset.range n, -p i * (v (i+1) - v i)) +
    (∑ i ∈ Finset.range n, jump (p i) (p (i+1)) (v (i+1))) =
      -p n * v n - (-p 0 * v 0) := by
  rw [← Finset.sum_add_distrib, ← Finset.sum_range_sub (fun i => -p i * v i) n]
  apply Finset.sum_congr rfl
  intro i _
  unfold jump
  ring

end
end CellsProofs.Tissue.MembranePressure

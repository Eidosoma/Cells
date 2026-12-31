import CellsProofs.Tissue.TubeCertificate

/-! # A sealed compliant component (FR-67)

A pressure port is excluded only in the set S. Other components may
be driven. A zero sum of injections fixes the volume of the sole wall.
Zero injection at every node also fixes every internal discharge.
-/

namespace CellsProofs.Tissue.TubeSealed

open TubePressure
open ReservoirFaceBalance (face_power)

variable {N E : Type*} [DecidableEq N] [Fintype E] [Fintype N]
variable (G : Network N E) {S free : Finset N} {k p source base pin : N → ℝ} {j : N}

/-- The exact rate and the anchor pressure follow from the sum of
injections. No rounding model for the computed pressure is assumed. -/
theorem anchor (hj : j ∈ S) (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    (noPort : S ⊆ free) (wall : 0 < k j) (rigid : ∀ i ∈ S, i ≠ j → k i = 0)
    (sol : Solves G free k source base pin p) (v h : ℝ) :
    p j = base j + (∑ i ∈ S, source i) / k j ∧
    v + h * (k j * (p j - base j)) = v + h * (∑ i ∈ S, source i) := by
  have rate := TubeCertificate.sole_wall G hj closed noPort rigid sol
  constructor
  · rw [← rate, mul_div_cancel_left₀ _ wall.ne']
    ring
  · rw [rate]

/-- A closed set with zero net flow at *each* node cannot support
circulation in the pressure law. All edge powers are nonnegative. -/
theorem no_circulation (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    (zero : ∀ i ∈ S, outflow G p i = 0) :
    ∀ e, G.tail e ∈ S → discharge G p e = 0 := by
  let w := fun i => if i ∈ S then p i else 0
  have h := face_power w (outflow G p) G.tail G.head (discharge G p) (fun _ => rfl)
  have lhs : ∑ i, w i * outflow G p i = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    by_cases hi : i ∈ S
    · rw [zero i hi, mul_zero]
    · simp [w, hi]
  rw [h] at lhs
  have nonneg (e : E) : 0 ≤ discharge G p e * (w (G.tail e) - w (G.head e)) := by
    by_cases hi : G.tail e ∈ S
    · simp only [w, if_pos hi, if_pos ((closed e).mp hi), discharge, mul_assoc, ← sq]
      exact mul_nonneg (G.positive e).le (sq_nonneg _)
    · simp [w, ← closed e, hi]
  have each := (Finset.sum_eq_zero_iff_of_nonneg (fun e _ => nonneg e)).mp lhs
  intro e he
  have z := each e (Finset.mem_univ e)
  simp only [w, if_pos he, if_pos ((closed e).mp he)] at z
  rcases mul_eq_zero.mp z with flow | drop
  · exact flow
  · rw [discharge, drop, mul_zero]

/-- In the unforced one-wall case the exact output is static even if
the common pressure has no exact binary64 representation. -/
theorem quiescent (hj : j ∈ S) (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    (noPort : S ⊆ free) (wall : 0 < k j) (rigid : ∀ i ∈ S, i ≠ j → k i = 0)
    (quiet : ∀ i ∈ S, source i = 0) (sol : Solves G free k source base pin p) (v h : ℝ) :
    p j = base j ∧ v + h * (k j * (p j - base j)) = v ∧
    ∀ e, G.tail e ∈ S → discharge G p e = 0 := by
  obtain ⟨hp, hv⟩ := anchor G hj closed noPort wall rigid sol v h
  simp only [Finset.sum_eq_zero quiet, zero_div, add_zero, mul_zero] at hp hv
  refine ⟨hp, hv, no_circulation G closed ?_⟩
  intro i hi
  have row := sol i
  rw [if_pos (noPort hi), quiet i hi] at row
  by_cases he : i = j
  · simpa [he, hp] using row
  · simpa [rigid i hi he] using row

end CellsProofs.Tissue.TubeSealed

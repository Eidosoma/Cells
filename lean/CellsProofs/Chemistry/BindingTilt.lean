import CellsProofs.Chemistry.BindingResolution

/-! # Binding sensitivity near the common direction

For two exclusive one-copy releases at equal free ligand x, the
directions (1+s,1-s) range continuously around the common mode.
Use the exact entries and, separately, the nearest stored entries.
The binder total and the reference concentrations are one mM.
-/

namespace CellsProofs.Chemistry.BindingTilt

open Real BindingCurvature BindingResolution
open scoped Matrix

noncomputable def response (H : Matrix (Fin 2) (Fin 2) ℝ) (s : ℝ) :=
  dotProduct ![1+s,1-s] (H *ᵥ ![1+s,1-s])

/-- The common and contrast contributions are nonnegative. They can be
evaluated without cancellation of order-one entries. -/
theorem split {x : ℝ} (hx : 0 < x) (s : ℝ) :
    response (exactMatrix x x) s =
      2*x*(1 + (1/(2+x))^2) + 2*(x + 1/(2+x))*s^2 := by
  have p : x/(x+x+x*x) = 1/(2+x) := by
    field_simp
    ring
  simp [response, exactMatrix, exclusive, p, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  field_simp
  ring

/-- At log free concentrations (-40,-40), even exact arithmetic on the
nearest stored entries retains less than one tenth of the true response
throughout this interval of nonzero tilts as well as at its center. -/
theorem loss {H : Matrix (Fin 2) (Fin 2) ℝ}
    (stored : ∀ i j, nearest (exactMatrix (exp (-40)) (exp (-40)) i j) (H i j))
    {s : ℝ} (small : |s| ≤ 1/2^30) :
    response H s = s^2 ∧
    10 * response H s < response (exactMatrix (exp (-40)) (exp (-40))) s := by
  have actual : response H s = s^2 := by
    rw [(equal_nearest H).mp stored]
    norm_num [response, pattern, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    ring
  refine ⟨actual, ?_⟩
  rw [actual, split (exp_pos _)]
  have lo : 42/10^19 < exp (-40) := by
    rw [show exp (-40) = exp (-1)^40 by simpa using exp_nat_mul (-1) 40]
    exact lt_of_lt_of_le (by norm_num : (42:ℝ)/10^19 < 0.36787944116^40)
      (pow_le_pow_left₀ (by norm_num) exp_neg_one_gt_d9.le 40)
  have hp : 1/3 ≤ 1/(2+exp (-40)) := by
    apply one_div_le_one_div_of_le (by positivity)
    linarith [exp_le_one_iff.mpr (by norm_num : (-40:ℝ) ≤ 0)]
  have h := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) hp 2)
    (exp_pos (-40)).le
  have hsq := pow_le_pow_left₀ (abs_nonneg _) small 2
  rw [sq_abs] at hsq
  linarith only [h, hsq, lo, show 0 ≤ (exp (-40) + 1/(2+exp (-40)))*s^2 by positivity]

end CellsProofs.Chemistry.BindingTilt

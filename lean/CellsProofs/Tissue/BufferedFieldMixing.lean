import CellsProofs.Tissue.ContinuumFieldExchange

/-! # Free-energy loss on equilibration of buffered field parcels

A species is a free ligand or a present binding form. Concentrations use one
common standard. Rows of the composition matrix count conserved ligands and
binder molecules. The destination is at chemical equilibrium at the weighted
source totals. Individual free ligand and form concentrations can change.
-/

namespace CellsProofs.Tissue.BufferedFieldMixing

open CellsProofs.Tissue.ContinuumFieldExchange (ideal relative relative_expand)
open scoped BigOperators

noncomputable section

variable {S R P : Type*} [Fintype S] [Fintype R] [Fintype P]

/-- Free-energy density divided by RT in the common concentration frame. -/
def energy (μ c : S → ℝ) : ℝ := ∑ s, ideal (μ s - 1) (c s)

def divergence (x y : S → ℝ) : ℝ := ∑ s, relative (x s) (y s)

def total (a : R → S → ℝ) (c : S → ℝ) (r : R) : ℝ := ∑ s, a r s * c s

theorem divergence_nonneg {x y : S → ℝ} (hx : ∀ s, 0 ≤ x s) (hy : ∀ s, 0 < y s) :
    0 ≤ divergence x y :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hy s).le
    (InformationTheory.klFun_nonneg (div_nonneg (hx s) (hy s).le))

theorem divergence_eq_zero {x y : S → ℝ} (hx : ∀ s, 0 ≤ x s) (hy : ∀ s, 0 < y s) :
    divergence x y = 0 ↔ x = y := by
  constructor
  · intro h
    funext s
    have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (hy i).le
      (InformationTheory.klFun_nonneg (div_nonneg (hx i) (hy i).le)))).mp h s (Finset.mem_univ s)
    exact (div_eq_one_iff_eq (hy s).ne').mp ((InformationTheory.klFun_eq_zero_iff
      (div_nonneg (hx s) (hy s).le)).mp ((mul_eq_zero.mp hz).resolve_left (hy s).ne'))
  · rintro rfl
    simp [divergence, relative, fun s => (hy s).ne', InformationTheory.klFun_one]

/-- At equilibrium the chemical potentials of the species are linear
combinations of the potentials of the conserved components. -/
theorem energy_difference (μ : S → ℝ) (a : R → S → ℝ) (u : R → ℝ) {x y : S → ℝ}
    (hx : ∀ s, 0 ≤ x s) (hy : ∀ s, 0 < y s)
    (stationary : ∀ s, Real.log (y s) + μ s = ∑ r, u r * a r s) :
    energy μ x - energy μ y =
      divergence x y + ∑ r, u r * (total a x r - total a y r) := by
  have terms (s : S) : ideal (μ s - 1) (x s) - ideal (μ s - 1) (y s) =
      relative (x s) (y s) + (∑ r, u r * a r s) * (x s - y s) := by
    rw [← stationary]
    rcases (hx s).eq_or_lt with hz | hp
    · rw [← hz]
      simp [relative, InformationTheory.klFun_zero, ideal]
      ring
    · rw [relative_expand (μ s - 1) hp (hy s)]
      unfold ideal
      ring
  unfold energy divergence
  rw [← Finset.sum_sub_distrib]
  simp_rw [terms, Finset.sum_add_distrib, Finset.sum_mul]
  congr 1
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r _
  simp only [total, ← Finset.sum_sub_distrib, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro s _
  ring

/-- Conservation of the weighted totals cancels the chemical-potential terms.
The destinations of the individual species need not be their arithmetic means. -/
theorem equilibrium_mixing (μ : S → ℝ) (a : R → S → ℝ) (u : R → ℝ)
    (w : P → ℝ) (x : P → S → ℝ) (y : S → ℝ) (hs : ∑ p, w p = 1)
    (hx : ∀ p s, 0 ≤ x p s) (hy : ∀ s, 0 < y s)
    (stationary : ∀ s, Real.log (y s) + μ s = ∑ r, u r * a r s)
    (conserved : ∀ r, ∑ p, w p * total a (x p) r = total a y r) :
    (∑ p, w p * energy μ (x p)) - energy μ y = ∑ p, w p * divergence (x p) y := by
  have cancel (r : R) : ∑ p, w p * (u r * (total a (x p) r - total a y r)) = 0 := by
    calc
      _ = u r * ∑ p, (w p * total a (x p) r - w p * total a y r) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro p _
        ring
      _ = 0 := by rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hs, one_mul, conserved]; ring
  calc
    _ = ∑ p, w p * (energy μ (x p) - energy μ y) := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hs, one_mul]
    _ = _ := by
      simp_rw [fun p => energy_difference μ a u (hx p) hy stationary, mul_add,
        Finset.sum_add_distrib, Finset.mul_sum]
      rw [Finset.sum_comm (s := (Finset.univ : Finset P)) (t := (Finset.univ : Finset R))]
      simp [cancel]

theorem weighted_heat_nonneg (thermalVolume : ℝ) (w : P → ℝ) (x : P → S → ℝ) (y : S → ℝ)
    (ht : 0 ≤ thermalVolume) (hw : ∀ p, 0 ≤ w p) (hx : ∀ p s, 0 ≤ x p s)
    (hy : ∀ s, 0 < y s) : 0 ≤ thermalVolume * ∑ p, w p * divergence (x p) y :=
  mul_nonneg ht (Finset.sum_nonneg fun p _ => mul_nonneg (hw p) (divergence_nonneg (hx p) hy))

/-- For H + B ⇌ HB, the bound form contains one of each component. Its
standard potential in this frame is log K relative to free H and B. -/
theorem monoprotic_bound_potential {h b hb k : ℝ} (hh : 0 < h) (hbase : 0 < b)
    (hbound : 0 < hb) (hk : 0 < k) (massAction : h * b = hb * k) :
    Real.log hb + Real.log k = Real.log h + Real.log b := by
  rw [← Real.log_mul hbound.ne' hk.ne', ← Real.log_mul hh.ne' hbase.ne', massAction]

end

end CellsProofs.Tissue.BufferedFieldMixing

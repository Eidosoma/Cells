import CellsProofs.Tissue.TriangulatedMembrane
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! # M2 chemical force under uniform expansion

The position step freezes the amounts on a closed mesh. The geometry is
measured in µm, µm² and µm³ with unit reference concentrations. The chemical
part of the force excludes bending, area and volume penalties and imposed pressure.
-/

namespace CellsProofs.Tissue.CoupledMembrane
noncomputable section
open Real

variable {I : Type*} [Fintype I]

/-- One ideal compartment, including an empty site by the zero-times-log
convention. The standard chemical potential mu is in units of RT. -/
def ideal (rt mu n size : ℝ) : ℝ :=
  rt * n * (mu + log n - log size - 1)

theorem resize (rt mu n : ℝ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    ideal rt mu n b - ideal rt mu n a = -rt * n * log (b / a) := by
  rw [log_div hb.ne' ha.ne']
  unfold ideal
  ring

/-- Position-dependent part at fixed amounts. Bulk amount B and each
surface amount S i are already summed over the species. -/
def energy (rt B : ℝ) (S : I → ℝ) (V : ℝ) (A : I → ℝ) : ℝ :=
  -rt * (B * log V + ∑ i, S i * log (A i))

def moment (rt B : ℝ) (S : I → ℝ) : ℝ := rt * (3 * B + 2 * ∑ i, S i)

theorem dilation (rt B : ℝ) (S : I → ℝ) {V r : ℝ} {A : I → ℝ}
    (hv : 0 < V) (ha : ∀ i, 0 < A i) (hr : 0 < r) :
    energy rt B S (r^3 * V) (fun i => r^2 * A i) - energy rt B S V A =
      -moment rt B S * log r := by
  have surf (i : I) : S i * log (r^2 * A i) =
      S i * (2 * log r) + S i * log (A i) := by
    rw [log_mul (pow_pos hr 2).ne' (ha i).ne', log_pow]
    norm_num
    ring
  unfold energy moment
  simp_rw [surf]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, log_mul (pow_pos hr 3).ne' hv.ne', log_pow]
  norm_num
  ring

/-- The oriented volume factor follows from the existing mesh theorem. The
dual-area scaling is a hypothesis on the supplied area rule. -/
theorem closed_mesh {F : Type*} [Fintype F] [Nonempty I] (a b c : F → I)
    (p : I → TriangulatedMembrane.Point) (d : TriangulatedMembrane.Point)
    (rt B : ℝ) (S A nextA : I → ℝ) {r : ℝ} (hr : 0 < r)
    (hv : 0 < TriangulatedMembrane.volume a b c p) (ha : ∀ i, 0 < A i)
    (hs : ∀ i, nextA i = r^2 * A i) :
    energy rt B S (TriangulatedMembrane.volume a b c (fun j k => r * p j k + d k)) nextA -
      energy rt B S (TriangulatedMembrane.volume a b c p) A = -moment rt B S * log r := by
  rw [TriangulatedMembrane.volume_similarity, funext hs]
  exact dilation rt B S hv ha hr

/-- Along the dilation path, the negative derivative at scale one is
the chemical force dotted with the unscaled vertex positions. -/
theorem dilation_derivative (rt B : ℝ) (S : I → ℝ) {V : ℝ} {A : I → ℝ}
    (hv : 0 < V) (ha : ∀ i, 0 < A i) :
    HasDerivAt (fun r : ℝ => energy rt B S (r^3 * V) (fun i => r^2 * A i))
      (-moment rt B S) 1 := by
  have h := ((hasDerivAt_log (one_ne_zero : (1 : ℝ) ≠ 0)).const_mul
    (-moment rt B S)).add_const (energy rt B S V A)
  rw [inv_one, mul_one] at h
  apply h.congr_of_eventuallyEq
  filter_upwards [lt_mem_nhds (zero_lt_one : (0 : ℝ) < 1)] with r hr
  exact sub_eq_iff_eq_add.mp (dilation rt B S hv ha hr)

/-- If the force is the negative position gradient, its radial work on
a unit dilation has this value regardless of the distribution on vertices. -/
theorem force_moment (rt B : ℝ) (S : I → ℝ) {V : ℝ} {A : I → ℝ}
    (hv : 0 < V) (ha : ∀ i, 0 < A i) (radial : I → ℝ)
    (hwork : HasDerivAt (fun r : ℝ => energy rt B S (r^3 * V) (fun i => r^2 * A i))
      (-(∑ i, radial i)) 1) :
    ∑ i, radial i = rt * (3 * B + 2 * ∑ i, S i) :=
  neg_injective (hwork.unique (dilation_derivative rt B S hv ha))

end
end CellsProofs.Tissue.CoupledMembrane

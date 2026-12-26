import CellsProofs.Accounting.Transfer
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Equal-area layers and gross donor reserves (FR-67)

For a circular tube, s = (radial distance / radius)² is the enclosed
area fraction. A fully developed parabolic profile is linear in s. The
profile itself is a physical assumption. All rates use one old state.
-/

namespace CellsProofs.Tissue.TubeTransport

open scoped BigOperators

/-- Integrate the signed flux density per unit area fraction. -/
theorem profile_integral (k a b : ℝ) :
    (∫ s in a..b, k * (1 - s)) = k * (b - b*b/2) - k * (a - a*a/2) := by
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun x => k * (x - x*x/2))
  · intro x _
    have hd := hasDerivAt_id' x
    convert (hd.sub ((hd.mul hd).div_const 2)).const_mul k using 1
    ring
  · exact (continuous_const.mul (continuous_const.sub continuous_id)).intervalIntegrable _ _

/-- Multiply the assumed axial speed by the cross-sectional area, then
convert m³/s to pL/s. The signed pressure drop is tail minus head. -/
theorem tube_discharge {r μ L : ℝ} (hr : 0 < r) (hμ : 0 < μ) (hL : 0 < L)
    (drop : ℝ) :
    10^15 * (∫ s in (0:ℝ)..1, (Real.pi * r^2 * (drop * r^2 / (4*μ*L))) * (1 - s)) =
      (10^15 * Real.pi * r^4 / (8*μ*L)) * drop ∧
    0 < 10^15 * Real.pi * r^4 / (8*μ*L) := by
  constructor
  · rw [profile_integral]
    field_simp [hμ.ne', hL.ne']
    ring
  · positivity

/-- On the positive-flow branch the Darcy friction factor times Reynolds
number is 64. The speed is the cross-sectional mean in SI units. -/
theorem darcy_reynolds {r μ L ρ speed drop : ℝ}
    (hr : 0 < r) (hμ : 0 < μ) (hL : 0 < L) (hρ : 0 < ρ) (hv : 0 < speed)
    (meanFlow : speed = drop * r^2 / (8 * μ * L)) :
    (2 * drop * (2*r) / (L * ρ * speed^2)) * (ρ * speed * (2*r) / μ) = 64 := by
  have h := (eq_div_iff (by positivity : (8:ℝ) * μ * L ≠ 0)).mp meanFlow
  rw [(eq_div_iff (pow_ne_zero 2 hr.ne')).mpr h.symm]
  field_simp
  ring

/-- Half the area transports three quarters of the flow. The fractions
apply to reverse flow too. -/
theorem layer_discharge (q : ℝ) :
    (∫ s in (0:ℝ)..(1/2), 2*q * (1-s)) = 3*q/4 ∧
    (∫ s in (1/2:ℝ)..1, 2*q * (1-s)) = q/4 := by
  rw [profile_integral, profile_integral]
  constructor <;> ring

/-- The sign of q selects the donor. Both diffusive withdrawals use the old state. -/
noncomputable def packet (q d a b : ℝ) : ℝ :=
  (d + max q 0) * a - (d + max (-q) 0) * b

theorem packet_reverse (q d a b : ℝ) : packet (-q) d b a = -packet q d a b := by
  simp [packet]

theorem uniform_packet (q d c : ℝ) : packet q d c c = q * c := by
  unfold packet
  rcases le_total 0 q with h | h
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
    ring
  · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
    ring

/-- The signed core-to-rim rate is forced by equal-volume storage. -/
theorem cross_rate (u cross : ℝ) :
    (3*u/4 - cross = u/2 ∧ u/4 + cross = u/2) ↔ cross = u/4 := by
  constructor
  · rintro ⟨h, _⟩
    linarith
  · rintro rfl
    constructor <;> ring

/-- u is the net port and edge inflow. At a common concentration, both
layers end at that concentration for any radial exchange conductance. -/
theorem uniform_layers (v h u d c : ℝ) (hv : 0 < v + h*u) :
    (c*v/2 + h * (3*u*c/4 - packet (u/4) d c c)) / ((v + h*u)/2) = c ∧
    (c*v/2 + h * (u*c/4 + packet (u/4) d c c)) / ((v + h*u)/2) = c := by
  rw [uniform_packet]
  constructor <;> apply (div_eq_iff (half_pos hv).ne').mpr <;> ring

/-- Exact gross withdrawal depends on the multiset of packets. Incoming
credits do not enter this test. The same comparison works for pL and amol. -/
theorem reserve_order {a b : List ℝ} (perm : a.Perm b) (cap old : ℝ) :
    a.sum ≤ cap * old ↔ b.sum ≤ cap * old := by rw [perm.sum_eq]

/-- Withdrawal from the old stock alone leaves the promised fraction
before any nonnegative credit. A cap of one allows exact depletion. -/
theorem reserve_floor {cap old debit credit : ℝ} (hc : cap ≤ 1) (ho : 0 ≤ old)
    (hd : debit ≤ cap * old) (hi : 0 ≤ credit) :
    0 ≤ (1-cap)*old ∧ (1-cap)*old ≤ old - debit + credit := by
  exact ⟨mul_nonneg (sub_nonneg.mpr hc) ho, by linarith⟩

/-- Each local transfer removes and adds the same amount. Count both
species in a conversion and account separately for external receipts. -/
theorem local_total {P T : Type*} [Fintype P] [DecidableEq P] [Fintype T]
    (fromPool toPool : T → P) (moved : T → ℝ) (old external : P → ℝ) :
    (∑ p, (old p + external p + Accounting.nodeChange fromPool toPool moved p)) =
      ∑ p, old p + ∑ p, external p := by
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Accounting.total_balance, add_zero]

end CellsProofs.Tissue.TubeTransport

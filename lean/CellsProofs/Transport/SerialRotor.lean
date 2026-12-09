import CellsProofs.Transport.ATPCycle
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.FieldSimp

/-! # Two-step ion-driven rotor at fixed ionic drive

`x` is the uncoupled ionic free energy in units of kBT. Positive `w` opposes
forward rotation. Holding ion availability, intermediate energy and drive split
fixed leaves one load-dependent transition weight in the four-term denominator.
-/

namespace CellsProofs.Transport.SerialRotor

noncomputable section

/-- The two drive-dependent transition weights and the unit reference weight. -/
def fixedWeight (x energy split : ℝ) : ℝ :=
  Real.exp (split * (-x - energy)) + Real.exp (-(1 - split) * (-x - energy)) + 1

def denominator (x energy split w : ℝ) : ℝ :=
  fixedWeight x energy split + Real.exp (w - energy)

def forward (capacity x energy split w : ℝ) : ℝ :=
  capacity * Real.exp (split * (-x - energy)) / denominator x energy split w

def backward (capacity x energy split w : ℝ) : ℝ :=
  forward capacity x energy split w * Real.exp (x + w)

def net (capacity x energy split w : ℝ) : ℝ :=
  forward capacity x energy split w - backward capacity x energy split w

def loadShare (x energy split w : ℝ) : ℝ :=
  Real.exp (w - energy) / denominator x energy split w

private theorem fixed_pos (x energy split : ℝ) : 0 < fixedWeight x energy split := by
  unfold fixedWeight
  positivity

private theorem denom_pos (x energy split w : ℝ) : 0 < denominator x energy split w :=
  add_pos (fixed_pos _ _ _) (Real.exp_pos _)

private theorem forward_pos {k : ℝ} (hk : 0 < k) (x e s w : ℝ) : 0 < forward k x e s w :=
  div_pos (mul_pos hk (Real.exp_pos _)) (denom_pos _ _ _ _)

private theorem cycle_flux {k : ℝ} (hk : 0 < k) (x e s w : ℝ) :
    net k x e s w = ATPCycle.flux true (Real.log (forward k x e s w)) (x + w) := by
  rw [ATPCycle.flux_eq_mass_action, Real.exp_log (forward_pos hk _ _ _ _)]
  unfold net backward
  ring

theorem zero_capacity (x e s w : ℝ) : net 0 x e s w = 0 := by
  simp [net, backward, forward]

theorem detailed_balance {k : ℝ} (hk : 0 < k) (x e s w : ℝ) :
    forward k x e s w / backward k x e s w = Real.exp (-(x + w)) := by
  rw [backward, Real.exp_neg]
  field_simp [(forward_pos hk x e s w).ne', (Real.exp_pos (x + w)).ne']

theorem forward_iff {k : ℝ} (hk : 0 < k) (x e s w : ℝ) :
    0 < net k x e s w ↔ w < -x := by
  rw [cycle_flux hk, ATPCycle.forward_iff]
  constructor <;> intro h <;> linarith

theorem reverse_iff {k : ℝ} (hk : 0 < k) (x e s w : ℝ) :
    net k x e s w < 0 ↔ -x < w := by
  rw [cycle_flux hk, ATPCycle.reverse_iff]
  constructor <;> intro h <;> linarith

theorem stall_iff {k : ℝ} (hk : 0 < k) (x e s w : ℝ) :
    net k x e s w = 0 ↔ w = -x := by
  rw [cycle_flux hk, ATPCycle.stall_iff]
  constructor <;> intro h <;> linarith

theorem loadShare_bounds (x e s w : ℝ) :
    0 < loadShare x e s w ∧ loadShare x e s w < 1 := by
  refine ⟨div_pos (Real.exp_pos _) (denom_pos _ _ _ _), ?_⟩
  rw [loadShare, div_lt_one (denom_pos _ _ _ _), denominator]
  exact lt_add_of_pos_left _ (fixed_pos _ _ _)

/-- The two positive one-way rates contribute to the engine's subtraction-free load slope. -/
theorem net_hasDerivAt (k x e s w : ℝ) :
    HasDerivAt (net k x e s)
      (-(loadShare x e s w * forward k x e s w +
         (1 - loadShare x e s w) * backward k x e s w)) w := by
  have hd : HasDerivAt (denominator x e s) (Real.exp (w - e)) w := by
    change HasDerivAt (fun z => fixedWeight x e s + Real.exp (z - e)) _ w
    simpa only [id_eq, mul_one] using
      (((hasDerivAt_id w).sub_const e).exp.const_add (fixedWeight x e s))
  have hf : HasDerivAt (forward k x e s) (-loadShare x e s w * forward k x e s w) w := by
    convert (hasDerivAt_const w (k * Real.exp (s * (-x - e)))).div hd
      (denom_pos x e s w).ne' using 1
    unfold loadShare forward
    field_simp [(denom_pos x e s w).ne']
    ring
  have he : HasDerivAt (fun z => Real.exp (x + z)) (Real.exp (x + w)) w := by
    simpa using ((hasDerivAt_id w).const_add x).exp
  convert hf.sub (hf.mul he) using 1
  unfold backward
  ring

theorem net_strictAnti {k : ℝ} (hk : 0 < k) (x e s : ℝ) : StrictAnti (net k x e s) := by
  apply strictAnti_of_hasDerivAt_neg (net_hasDerivAt k x e s)
  intro w
  have ⟨hl, hu⟩ := loadShare_bounds x e s w
  have hf := forward_pos hk x e s w
  have hb : 0 < backward k x e s w := mul_pos hf (Real.exp_pos _)
  exact neg_neg_of_pos (add_pos (mul_pos hl hf) (mul_pos (sub_pos.mpr hu) hb))

/-- Nonnegative drag makes the right-hand side of the rate equation antitone in trial rate. -/
theorem steady_rate_unique {k x e s w₀ r j₁ j₂ : ℝ} (hk : 0 < k) (hr : 0 ≤ r)
    (h₁ : j₁ = net k x e s (w₀ + r * j₁)) (h₂ : j₂ = net k x e s (w₀ + r * j₂)) :
    j₁ = j₂ := by
  have anti : Antitone (fun j => net k x e s (w₀ + r * j)) :=
    fun _ _ h => (net_strictAnti hk x e s).antitone
      (add_le_add_left (mul_le_mul_of_nonneg_left h hr) w₀)
  rcases le_total j₁ j₂ with h | h
  · exact le_antisymm h (h₂.trans_le ((anti h).trans h₁.ge))
  · exact le_antisymm (h₁.trans_le ((anti h).trans h₂.ge)) h

/-- At stall the viscous term vanishes, so the external work alone balances the ionic drive. -/
theorem steady_stall_iff {k x e s w₀ r j : ℝ} (hk : 0 < k) (hr : 0 ≤ r)
    (hj : j = net k x e s (w₀ + r * j)) : j = 0 ↔ w₀ = -x := by
  constructor
  · rintro rfl
    exact (stall_iff hk x e s w₀).mp (by simpa using hj.symm)
  · intro h
    exact steady_rate_unique hk hr hj (by simpa using ((stall_iff hk x e s w₀).mpr h).symm)

/-- On a single uncoupled shaft, increasing nonnegative viscous drag lowers the positive
steady rate at the same drive and externally imposed work. -/
theorem speed_decreases_with_drag {k x e s w₀ r₁ r₂ j₁ j₂ : ℝ} (hk : 0 < k)
    (hr : 0 ≤ r₁) (hdrag : r₁ < r₂) (hpos : 0 < j₁)
    (h₁ : j₁ = net k x e s (w₀ + r₁ * j₁)) (h₂ : j₂ = net k x e s (w₀ + r₂ * j₂)) :
    j₂ < j₁ := by
  by_contra! h
  have hw := (mul_lt_mul_of_pos_right hdrag hpos).trans_le
    (mul_le_mul_of_nonneg_left h (hr.trans hdrag.le))
  have hj := net_strictAnti hk x e s (add_lt_add_left hw w₀)
  rw [← h₁, ← h₂] at hj
  exact (not_lt_of_ge h) hj

/-- In forward rotation, turn work divided by the available energy per ion is a strict
lower bound on ions per turn if each step transports one ion. Both energies use kBT. -/
theorem ions_per_turn_lower_bound {k drive e s turnWork steps : ℝ}
    (hk : 0 < k) (hd : 0 < drive) (hn : 0 < steps)
    (h : 0 < net k (-drive) e s (turnWork / steps)) : turnWork / drive < steps := by
  have hw := (forward_iff hk (-drive) e s _).mp h
  rw [neg_neg, div_lt_iff₀ hn] at hw
  rwa [div_lt_iff₀ hd, mul_comm]

end

end CellsProofs.Transport.SerialRotor

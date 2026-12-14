import CellsProofs.Chemistry.RateEquations
import Mathlib.Tactic.Ring

/-! # Local reactions across symmetric division

Amounts are in fmol, volume in pL. The rate per volume may depend on every
concentration. For the comparison all three cells use the same function,
including kinetic constants, standard state and control multipliers. -/

namespace CellsProofs.Chemistry.ReactionDivision

noncomputable section

variable {I : Type*}

def scale (a : ℝ) (n : I → ℝ) : I → ℝ := fun i => a * n i

def conc (v : ℝ) (n : I → ℝ) : I → ℝ := fun i => n i / v

theorem conc_scale {a : ℝ} (ha : a ≠ 0) (v : ℝ) (n : I → ℝ) :
    conc (a*v) (scale a n) = conc v n := by
  funext i
  exact mul_div_mul_left (n i) v ha

/-- The same statement applies separately to forward and reverse fluxes. -/
theorem total_rate (density : (I → ℝ) → ℝ) (v : ℝ) (n : I → ℝ) :
    let d := conc ((1/2)*v) (scale (1/2) n)
    ((1/2)*v) * density d + ((1/2)*v) * density d = v * density (conc v n) := by
  dsimp only
  rw [conc_scale (by norm_num)]
  ring

/-- The affinity A/RT is positive for forward flux. The existing flux lemma
takes the opposite sign, ΔG/RT. Both daughter and parent stall at A = 0. -/
theorem passive_stall {v k : ℝ} (hv : 0 < v) (hk : 0 < k)
    (affinity : (I → ℝ) → ℝ) (n : I → ℝ) :
    RateEquations.flux true (((1/2)*v)*k)
      (-affinity (conc ((1/2)*v) (scale (1/2) n))) = 0 ↔ affinity (conc v n) = 0 := by
  rw [conc_scale (by norm_num),
    (RateEquations.direction_and_stall (by positivity : 0 < ((1/2)*v)*k) _).2.2,
    neg_eq_zero]

/-- A common multiplier is sufficient. For a nonzero density, preserving the
instantaneous total requires the two multipliers to average to the parent's. -/
theorem multiplier_condition {rate : ℝ} (h : rate ≠ 0) (p l r : ℝ) :
    l * (rate/2) + r * (rate/2) = p * rate ↔ (l + r)/2 = p := by
  rw [show l * (rate/2) + r * (rate/2) = ((l+r)/2) * rate by ring]
  exact ⟨mul_right_cancel₀ h, fun he => by rw [he]⟩

/-- The stoichiometric sum of local rates per volume is F. Volume stays
fixed throughout this half-step. -/
def slope (F : (I → ℝ) → I → ℝ) (v : ℝ) (y : I → ℝ) : I → ℝ :=
  scale v (F (conc v y))

theorem slope_scale (F : (I → ℝ) → I → ℝ) {a : ℝ} (ha : a ≠ 0)
    (v : ℝ) (y : I → ℝ) :
    slope F (a*v) (scale a y) = scale a (slope F v y) := by
  unfold slope
  rw [conc_scale ha]
  funext i
  exact mul_assoc _ _ _

/-- SSPRK(3,3) as three evaluations of the concentration-dependent network. -/
def step (F : (I → ℝ) → I → ℝ) (v h : ℝ) (y : I → ℝ) : I → ℝ :=
  let s := slope F v y
  let t := slope F v (fun i => y i + h * s i)
  let u := slope F v (fun i => y i + h * (s i + t i)/4)
  fun i => y i + h * (s i + t i + 4*u i)/6

theorem step_scale (F : (I → ℝ) → I → ℝ) {a : ℝ} (ha : a ≠ 0)
    (v h : ℝ) (y : I → ℝ) :
    step F (a*v) h (scale a y) = scale a (step F v h y) := by
  let s := slope F v y
  let t := slope F v (fun i => y i + h * s i)
  have e₂ : (fun i => scale a y i + h * scale a s i) =
      scale a (fun i => y i + h * s i) := by
    funext i
    unfold scale
    ring
  have e₃ : (fun i => scale a y i + h * (scale a s i + scale a t i)/4) =
      scale a (fun i => y i + h * (s i + t i)/4) := by
    funext i
    unfold scale
    ring
  dsimp only [step]
  rw [slope_scale F ha, e₂, slope_scale F ha, e₃, slope_scale F ha]
  funext i
  unfold scale
  ring

/-- For each species, two independent daughter steps add up to one continued
parent step. Only live cells contribute to either side. -/
theorem daughters_step (F : (I → ℝ) → I → ℝ) (v h : ℝ) (y : I → ℝ) (i : I) :
    let daughter := step F ((1/2)*v) h (scale (1/2) y)
    daughter i + daughter i = step F v h y i := by
  dsimp only
  rw [step_scale F (by norm_num)]
  unfold scale
  ring

end
end CellsProofs.Chemistry.ReactionDivision

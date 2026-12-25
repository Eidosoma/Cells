import CellsProofs.Chemistry.RespiratoryQuinone

/-! # Quinol oxidase at zero net turnover

Voltage V and ΔpH both use N minus P. β = F/(RT) in inverse volts.
Chemical potentials are in units of RT. All concentrations, including
the reference concentration, use the same unit. Water has unit activity.
-/

namespace CellsProofs.Chemistry.QuinolOxidase
open CellsProofs.Chemistry.RespiratoryQuinone
noncomputable section

/-- The part of the redox load independent of the quinone/quinol ratio. -/
def load (μQ μQH₂ μO c₀ o : ℝ) : ℝ :=
  2 * (μQ - μQH₂) - μO + Real.log c₀ - Real.log o

/-- The machine reads the free ratio r = [Q]/[QH₂] and the free proton gradient. -/
def affinity (h : Count) (b r ΔpH β V : ℝ) : ℝ :=
  b + 2 * Real.log r + (h.val : ℝ) * (Real.log 10 * ΔpH - β * V)

/-- Recover the machine expression from the five chemical rows of the cycle. -/
theorem from_free_concentrations (h : Count) (μQ μQH₂ μO μH β V : ℝ)
    {q qh₂ o n p c₀ : ℝ} (hq : 0 < q) (hr : 0 < qh₂) (ho : 0 < o)
    (hn : 0 < n) (hp : 0 < p) (hc : 0 < c₀) :
    oxidaseEnergy h (μQ + Real.log (q / c₀)) (μQH₂ + Real.log (qh₂ / c₀))
      (μO + Real.log (o / c₀)) (μH + Real.log (n / c₀)) (μH + Real.log (p / c₀)) (β * V) =
    affinity h (load μQ μQH₂ μO c₀ o) (q / qh₂) (Real.log (p / n) / Real.log 10) β V := by
  rw [oxidaseEnergy, affinity, load,
    mul_div_cancel₀ _ (Real.log_pos (by norm_num : (1 : ℝ) < 10)).ne',
    Real.log_div hq.ne' hc.ne', Real.log_div hr.ne' hc.ne', Real.log_div ho.ne' hc.ne',
    Real.log_div hn.ne' hc.ne', Real.log_div hp.ne' hc.ne', Real.log_div hq.ne' hr.ne',
    Real.log_div hp.ne' hn.ne']
  ring

/-- Changing reference concentration also shifts the standard potentials. -/
theorem reference_change (μQ μQH₂ μO o : ℝ) {c d : ℝ} (hc : 0 < c) (hd : 0 < d) :
    let shift := Real.log (d / c)
    load (μQ + shift) (μQH₂ + shift) (μO + shift) d o = load μQ μQH₂ μO c o := by
  dsimp [load]
  rw [Real.log_div hd.ne' hc.ne']
  ring

theorem stall_voltage_iff (h : Count) (hh : h.val ≠ 0) {β : ℝ} (hb : 0 < β)
    (logK b r ΔpH V : ℝ) :
    oxidaseRate logK (affinity h b r ΔpH β V) = 0 ↔
    V = (b + 2 * Real.log r + h.val * (Real.log 10 * ΔpH)) / (h.val * β) := by
  have hn : (h.val : ℝ) ≠ 0 := by exact_mod_cast hh
  rw [(oxidase_direction ..).2.2, affinity, eq_div_iff (mul_ne_zero hn hb.ne')]
  constructor <;> intro eq <;> linarith only [eq]

theorem stall_delta_pH_iff (h : Count) (hh : h.val ≠ 0) (logK b r ΔpH β V : ℝ) :
    oxidaseRate logK (affinity h b r ΔpH β V) = 0 ↔
    ΔpH = (h.val * (β * V) - (b + 2 * Real.log r)) / (h.val * Real.log 10) := by
  have hn : (h.val : ℝ) ≠ 0 := by exact_mod_cast hh
  have ht := Real.log_pos (by norm_num : (1 : ℝ) < 10)
  rw [(oxidase_direction ..).2.2, affinity, eq_div_iff (mul_ne_zero hn ht.ne')]
  constructor <;> intro eq <;> linarith only [eq]

/-- All counts, including zero, admit a unique positive stall ratio. -/
theorem stall_ratio_iff (h : Count) {r : ℝ} (hr : 0 < r) (logK b ΔpH β V : ℝ) :
    oxidaseRate logK (affinity h b r ΔpH β V) = 0 ↔
    r = Real.exp (-(b + h.val * (Real.log 10 * ΔpH - β * V)) / 2) := by
  rw [(oxidase_direction ..).2.2, affinity]
  constructor
  · intro eq
    have e : Real.log r = -(b + h.val * (Real.log 10 * ΔpH - β * V)) / 2 := by
      linarith only [eq]
    rw [← e, Real.exp_log hr]
  · intro eq
    rw [eq, Real.log_exp]
    ring

/-- A pH shift and its matching N-minus-P voltage shift leave the driving
force unchanged at fixed composition. -/
theorem matched_clamps (h : Count) {β : ℝ} (hb : 0 < β) (b r ΔpH V δ : ℝ) :
    affinity h b r (ΔpH + δ) β (V + Real.log 10 * δ / β) = affinity h b r ΔpH β V := by
  unfold affinity
  rw [mul_add β, mul_div_cancel₀ _ hb.ne']
  ring

/-- Quadrupling free oxygen and doubling the quinone ratio together preserve
stall, even if the two positive kinetic prefactors differ. -/
theorem fourfold_oxygen (h : Count) {r o : ℝ} (hr : 0 < r) (ho : 0 < o)
    (k₁ k₂ μQ μQH₂ μO c₀ ΔpH β V : ℝ) :
    oxidaseRate k₂ (affinity h (load μQ μQH₂ μO c₀ (4 * o)) (2 * r) ΔpH β V) = 0 ↔
    oxidaseRate k₁ (affinity h (load μQ μQH₂ μO c₀ o) r ΔpH β V) = 0 := by
  have two : (2 : ℝ) ≠ 0 := by norm_num
  have four : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
  rw [(oxidase_direction ..).2.2, (oxidase_direction ..).2.2]
  unfold affinity load
  rw [Real.log_mul (by norm_num : (4 : ℝ) ≠ 0) ho.ne', Real.log_mul two hr.ne', four]
  ring_nf

/-- At h = 0 the chemical ratio either stalls at every voltage and pH or at none. -/
theorem neutral_stall_iff {r : ℝ} (hr : 0 < r) (logK b ΔpH β V : ℝ) :
    oxidaseRate logK (affinity 0 b r ΔpH β V) = 0 ↔ r = Real.exp (-b / 2) := by
  simpa using stall_ratio_iff 0 hr logK b ΔpH β V

end
end CellsProofs.Chemistry.QuinolOxidase

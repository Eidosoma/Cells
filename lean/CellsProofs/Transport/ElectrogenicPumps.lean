import CellsProofs.Transport.ATPCycle
import Mathlib.Tactic.Ring

/-! # Sodium–potassium and calcium pump charge

The ratios are ln(inside activity / outside activity), fuel is the free-energy
change of ATP hydrolysis in units of RT, and ψ = F(V_inside − V_outside)/(RT).
Positive cycles hydrolyse ATP. The calcium law transports calcium alone.
-/

namespace CellsProofs.Transport.ElectrogenicPumps

open CellsProofs.Transport.ATPCycle

noncomputable section

def nakEnergy (fuel naRatio kRatio ψ : ℝ) : ℝ :=
  fuel - 3 * (naRatio + ψ) + 2 * (kRatio + ψ)

def calciumEnergy (fuel caRatio ψ : ℝ) : ℝ :=
  fuel - (caRatio + 2 * ψ)

theorem nak_stall_iff (logForward fuel naRatio kRatio ψ : ℝ) :
    flux true logForward (nakEnergy fuel naRatio kRatio ψ) = 0 ↔
      ψ = fuel - 3 * naRatio + 2 * kRatio := by
  rw [stall_iff, nakEnergy]
  constructor <;> intro h <;> linarith only [h]

theorem calcium_stall_iff (logForward fuel caRatio ψ : ℝ) :
    flux true logForward (calciumEnergy fuel caRatio ψ) = 0 ↔
      ψ = (fuel - caRatio) / 2 := by
  rw [stall_iff, calciumEnergy]
  constructor <;> intro h <;> linarith only [h]

theorem nak_forward_iff (logForward fuel naRatio kRatio ψ : ℝ) :
    0 < flux true logForward (nakEnergy fuel naRatio kRatio ψ) ↔
      fuel - 3 * naRatio + 2 * kRatio < ψ := by
  rw [forward_iff, nakEnergy]
  constructor <;> intro h <;> linarith only [h]

theorem calcium_forward_iff (logForward fuel caRatio ψ : ℝ) :
    0 < flux true logForward (calciumEnergy fuel caRatio ψ) ↔
      (fuel - caRatio) / 2 < ψ := by
  rw [forward_iff, calciumEnergy]
  constructor <;> intro h <;> linarith only [h]

/-- Valence-weighted outward ion flux: 3 Na out, 2 K in, 1 divalent Ca out. -/
def outwardCharge (jNaK jCa : ℝ) : ℝ :=
  3 * jNaK - 2 * jNaK + 2 * jCa

theorem charge_per_cycle (jNaK jCa : ℝ) :
    outwardCharge jNaK jCa = jNaK + 2 * jCa := by unfold outwardCharge; ring

theorem voltage_work (nakFuel caFuel naRatio kRatio caRatio ψ jNaK jCa : ℝ) :
    jNaK * (nakEnergy nakFuel naRatio kRatio ψ - nakEnergy nakFuel naRatio kRatio 0) +
      jCa * (calciumEnergy caFuel caRatio ψ - calciumEnergy caFuel caRatio 0) =
      -ψ * outwardCharge jNaK jCa := by
  unfold nakEnergy calciumEnergy outwardCharge
  ring

theorem zero_current_iff (jNaK jCa : ℝ) :
    outwardCharge jNaK jCa = 0 ↔ jNaK = -2 * jCa := by
  rw [charge_per_cycle]
  constructor <;> intro h <;> linarith only [h]

section EmptyPools

/-- Concentration factors of the two directional Na/K rates on maintained fuel (FR-59).
`a` includes capacity, availability and ATP saturation. `d` is the positive
fuel and voltage factor. Both rates share the same saturation denominator. -/
def denominator (kmNa kmK ni ko : ℝ) : ℝ := (kmNa ^ 3 + ni ^ 3) * (kmK ^ 2 + ko ^ 2)

def nakForward (a kmNa kmK ni ko : ℝ) : ℝ :=
  a * ni ^ 3 * ko ^ 2 / denominator kmNa kmK ni ko

def nakReverse (a d kmNa kmK ni no ki ko : ℝ) : ℝ :=
  a * d * no ^ 3 * ki ^ 2 / denominator kmNa kmK ni ko

theorem denominator_pos {kmNa kmK ni ko : ℝ} (hn : 0 < kmNa) (hk : 0 < kmK)
    (hi : 0 ≤ ni) : 0 < denominator kmNa kmK ni ko := by
  unfold denominator
  positivity

theorem directional_rates_nonneg {a d kmNa kmK ni no ki ko : ℝ}
    (ha : 0 ≤ a) (hd : 0 ≤ d) (hn : 0 < kmNa) (hk : 0 < kmK) (hi : 0 ≤ ni)
    (ho : 0 ≤ no) : 0 ≤ nakForward a kmNa kmK ni ko ∧ 0 ≤ nakReverse a d kmNa kmK ni no ki ko := by
  have hD := denominator_pos (ko := ko) hn hk hi
  unfold nakForward nakReverse
  constructor <;> apply div_nonneg _ hD.le <;> positivity

theorem empty_substrate (a d kmNa kmK ni no ki ko : ℝ) :
    nakForward a kmNa kmK 0 ko = 0 ∧ nakForward a kmNa kmK ni 0 = 0 ∧
    nakReverse a d kmNa kmK ni 0 ki ko = 0 ∧ nakReverse a d kmNa kmK ni no 0 ko = 0 := by
  simp [nakForward, nakReverse]

/-- In particular the rate at zero external K is its continuous limit. -/
theorem continuous_external_k (a d no ki : ℝ) {kmNa kmK ni : ℝ}
    (hn : 0 < kmNa) (hk : 0 < kmK) (hi : 0 ≤ ni) :
    Continuous (fun ko => nakForward a kmNa kmK ni ko) ∧
    Continuous (fun ko => nakReverse a d kmNa kmK ni no ki ko) := by
  have hD : Continuous (denominator kmNa kmK ni) := by
    change Continuous (fun ko => (kmNa ^ 3 + ni ^ 3) * (kmK ^ 2 + ko ^ 2))
    fun_prop
  have hne := fun ko => (denominator_pos (ko := ko) hn hk hi).ne'
  exact ⟨Continuous.div (by fun_prop) hD hne, continuous_const.div hD hne⟩

/-- At zero external K, a positive reverse rate can supply K to the empty pool. -/
theorem reverse_at_empty_external_k {a d kmNa kmK ni no ki : ℝ}
    (ha : 0 < a) (hd : 0 < d) (hn : 0 < kmNa) (hk : 0 < kmK)
    (hi : 0 ≤ ni) (ho : 0 < no) (hki : 0 < ki) : 0 < nakReverse a d kmNa kmK ni no ki 0 := by
  apply div_pos _ (denominator_pos hn hk hi)
  positivity

/-- In the interior the older law's reverse-to-forward mass-action ratio
recovers the closed-domain rates. The division by substrate is used only here. -/
theorem interior_net (a d no ki : ℝ) {kmNa kmK ni ko : ℝ}
    (hn : 0 < kmNa) (hk : 0 < kmK) (hi : 0 < ni) (ho : 0 < ko) :
    nakForward a kmNa kmK ni ko - nakReverse a d kmNa kmK ni no ki ko =
      nakForward a kmNa kmK ni ko * (1 - d * (no / ni) ^ 3 * (ki / ko) ^ 2) := by
  have hD := (denominator_pos (ko := ko) hn hk hi.le).ne'
  unfold nakForward nakReverse
  field_simp [hD, hi.ne', ho.ne']
  ring

end EmptyPools

end

end CellsProofs.Transport.ElectrogenicPumps

import CellsProofs.Transport.OsmoticWater
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-! FR-39 on the continuous part of a single vesicle's trajectory. Water flow
is positive into the lumen, while convective and diffusive cargo flux are
positive out. Pressures are Pa, areas m², volumes m³, and energies in kBT. -/

namespace CellsProofs.Chemistry.VesicleMechanics

open CellsProofs.Transport.OsmoticWater (flow)

noncomputable section

def tension (k strain : ℝ) : ℝ := k * max 0 strain

def stretchEnergy (k areaRef kT strain : ℝ) : ℝ :=
  k * areaRef * (max 0 strain) ^ 2 / (2 * kT)

theorem tension_energy (k areaRef kT strain : ℝ) (ht : 0 < kT) :
    2 * kT * stretchEnergy k areaRef kT strain = areaRef * max 0 strain * tension k strain := by
  unfold tension stretchEnergy
  field_simp
  ring

theorem floppy {strain : ℝ} (hs : strain ≤ 0) (k areaRef kT : ℝ) :
    tension k strain = 0 ∧ stretchEnergy k areaRef kT strain = 0 := by
  simp [tension, stretchEnergy, max_eq_left hs]

theorem stretch_nonneg {k areaRef kT : ℝ} (hk : 0 ≤ k) (ha : 0 < areaRef) (ht : 0 < kT)
    (strain : ℝ) : 0 ≤ stretchEnergy k areaRef kT strain := by
  unfold stretchEnergy
  positivity

/-- Bath-minus-lumen water potential at a Laplace pressure jump. The flow's
heat is proportional to the square of the net pressure drive. -/
theorem water_dissipation {area lp kT : ℝ} (ha : 0 ≤ area) (hp : 0 ≤ lp) (ht : 0 < kT)
    (piIn piOut laplace : ℝ) :
    0 ≤ flow (area * lp) (-piOut) (laplace - piIn) * (piIn - piOut - laplace) / kT := by
  unfold flow
  have h : -piOut - (laplace - piIn) = piIn - piOut - laplace := by ring
  rw [h, mul_assoc (area * lp), ← sq]
  positivity

/-- Continuous books while a pore is open. The diffusive flux is signed and
the convective flux carries the lumen concentration. -/
def volumeRate (waterIn poreOut : ℝ) : ℝ := waterIn - poreOut

def cargoRate (c poreOut diffusionOut : ℝ) : ℝ := -(poreOut * c + diffusionOut)

/-- The pore's diffusive conductance includes its length and both access resistances. -/
def diffusionFlux (r h d inside outside : ℝ) : ℝ :=
  (2 * Real.pi * r ^ 2 / (2 * h + Real.pi * r)) * d * (inside - outside)

theorem diffusion_down_gradient {r h d : ℝ} (hr : 0 < r) (hh : 0 < h) (hd : 0 ≤ d)
    (inside outside : ℝ) : 0 ≤ diffusionFlux r h d inside outside * (inside - outside) := by
  unfold diffusionFlux
  rw [mul_assoc _ (inside - outside), ← sq]
  positivity

theorem inventory_rates (waterIn poreOut c diffusionOut : ℝ) :
    volumeRate waterIn poreOut + poreOut = waterIn ∧
    cargoRate c poreOut diffusionOut + poreOut * c + diffusionOut = 0 := by
  unfold volumeRate cargoRate
  constructor <;> ring

/-- With other reactions absent, concentration is amount over volume.
Convecting well-mixed liquid at concentration c cancels in its slope. -/
theorem cargo_concentration_rate (c waterIn poreOut diffusionOut : ℝ) {v : ℝ} (hv : 0 < v) :
    (cargoRate c poreOut diffusionOut * v - (c * v) * volumeRate waterIn poreOut) / v ^ 2 =
      -(diffusionOut + c * waterIn) / v := by
  unfold volumeRate cargoRate
  field_simp [hv.ne']
  ring

end

end CellsProofs.Chemistry.VesicleMechanics

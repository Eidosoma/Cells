import CellsProofs.Tissue.CellReplacement
import CellsProofs.Tissue.BufferedFieldMixing
import CellsProofs.Tissue.MembraneInsertion
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.Round

/-! # Geometric growth and the fixed-stock volume correction

The rod length is tip to tip. Geometry uses SI lengths and areas and pL volumes.
Energy differences use pJ when the coefficient RT is in pJ per fmol.
-/

namespace CellsProofs.Tissue.CellGrowth

open CellsProofs.Tissue.CellReplacement (ideal ideal_at_volume)
open CellsProofs.Tissue.MembraneInsertion (heat heat_eq_squares)

noncomputable section

/-- A cylinder and two hemispheres. Subtract two radii from the overall length. -/
def rodVolume (r l : ℝ) : ℝ :=
  10^15 * (Real.pi * r^2 * (l - 2*r) + 4 * Real.pi * r^3 / 3)

def rodArea (r l : ℝ) : ℝ :=
  2 * Real.pi * r * (l - 2*r) + 4 * Real.pi * r^2

theorem rod_increment {r : ℝ} (hr : 0 < r) (l dv : ℝ) :
    let dl := dv / (10^15 * Real.pi * r^2)
    rodVolume r (l + dl) - rodVolume r l = dv ∧
      rodArea r (l + dl) - rodArea r l = (2/r) * (dv/10^15) := by
  have hp := Real.pi_pos
  dsimp only [rodVolume, rodArea]
  constructor <;> field_simp <;> ring

/-- The coefficient includes the sphere area constant and the pL conversion.
The engine evaluates the two parenthesized differences with log1p and expm1. -/
theorem sphere_increment (k : ℝ) {v dv : ℝ} (hv : 0 < v) (hd : 0 ≤ dv) :
    k * v ^ (2/3 : ℝ) * (Real.exp ((2/3) * Real.log (1 + dv/v)) - 1) =
      k * (v + dv) ^ (2/3 : ℝ) - k * v ^ (2/3 : ℝ) := by
  have h : v + dv = v * (1 + dv/v) := by field_simp
  have hq : 0 < 1 + dv/v := by positivity
  rw [h, Real.mul_rpow hv.le hq.le, Real.rpow_def_of_pos hq]
  rw [mul_comm (Real.log _)]
  ring

theorem patch_area {P : Type*} [Fintype P] (share : P → ℝ) (da : ℝ)
    (h : ∑ p, share p = 1) : ∑ p, share p * da = da := by
  rw [← Finset.sum_mul, h, one_mul]

/-- Area scaling of hydraulic conductance assumes fixed permeability. -/
theorem water_conductance {initial : ℝ} (ha : 0 < initial) (perArea area drive : ℝ) :
    (perArea * initial) * (area / initial) * drive = perArea * area * drive := by
  field_simp
  ring

/-- Fixed charge and zero electrode work on a single patch give exactly the
loss of stored field energy, also when the added capacitance is zero. -/
theorem fixed_charge_loss {c dc v v' : ℝ} (hq : (c + dc) * v' = c * v) :
    (10^12 / 2) * (c * (v' - v)^2 + dc * v'^2) =
      (10^12 / 2) * (c * v^2 - (c + dc) * v'^2) := by
  linear_combination 10^12 * v' * hq

/-- The growth ledger adds heat and subtracts signed external work. Either
choice supplies the same correction under the insertion balance condition. -/
theorem capacitor_booking {P : Type*} [Fintype P] (c dc v dv : P → ℝ) (asWork : Bool)
    (h : ∑ k, dv k * (dc k * v k + (c k + dc k) * dv k) = 0) :
    let loss := (10^12 / 2) * ∑ k, (c k * dv k ^ 2 + dc k * (v k + dv k) ^ 2)
    (if asWork then 0 else loss) - (if asWork then -loss else 0) = heat dc v dv := by
  rw [heat_eq_squares c dc v dv h]
  cases asWork <;> simp

theorem ideal_dilution {n v v' : ℝ} (rt : ℝ) (hn : 0 < n) (hv : 0 < v) (hv' : 0 < v') :
    rt * (ideal n v' - ideal n v) = -rt * n * Real.log (v'/v) := by
  rw [ideal_at_volume hn hv' hv]
  ring

/-- For any equilibrium free energy, use current stocks in both volume corrections.
The intermediate volume step has fixed stocks, while the following chemical step
may change them. -/
theorem volume_bridge {S : Type*} (F : S → ℝ → ℝ) (n n' : S) (ref v v' : ℝ) :
    F n' ref - F n ref + ((F n' v' - F n' ref) - (F n v - F n ref)) -
      (F n v' - F n v) = F n' v' - F n v' := by ring

theorem telescope (energy : ℝ → ℝ) (volume : ℕ → ℝ) (k : ℕ) :
    ∑ i ∈ Finset.range k, (energy (volume (i+1)) - energy (volume i)) =
      energy (volume k) - energy (volume 0) :=
  Finset.sum_range_sub (fun i => energy (volume i)) k

/-- With a single ligand per occupied site the total-ligand shortcut
overcounts osmotic pressure by one free-particle term per bound ligand. -/
theorem osmotic_excess (rt free occupied vacant rest v : ℝ) :
    rt * ((free + occupied + (vacant + occupied) + rest) / v) -
      rt * ((free + vacant + occupied + rest) / v) = rt * occupied / v := by ring

/-- Monoprotic ideal mixture in units of RT. Concentrations are numerical mM
relative to 1 mM. Only the occupied form carries the log K standard potential. -/
def bufferEnergy (v h b hb k : ℝ) : ℝ :=
  v * (h * (Real.log h - 1) + b * (Real.log b - 1) +
    hb * (Real.log hb + Real.log k - 1))

theorem buffer_endpoint {v h b hb k ligand binder : ℝ}
    (hh : 0 < h) (hbase : 0 < b) (hbound : 0 < hb) (hk : 0 < k)
    (eq : h * b = hb * k) (hl : ligand = v * (h + hb)) (hbinder : binder = v * (b + hb)) :
    bufferEnergy v h b hb k =
      ligand * Real.log h + binder * Real.log b - v * h - binder := by
  rw [bufferEnergy, BufferedFieldMixing.monoprotic_bound_potential hh hbase hbound hk eq,
    hl, hbinder]
  ring

/-- At fixed totals, take the difference of the reduced endpoints above.
The change in free ligand count remains even though total ligand is fixed. -/
theorem buffer_change (ligand binder v w : ℝ) {h h' b b' : ℝ}
    (hh : 0 < h) (hh' : 0 < h') (hb : 0 < b) (hb' : 0 < b') :
    (ligand * Real.log h' + binder * Real.log b' - w * h' - binder) -
      (ligand * Real.log h + binder * Real.log b - v * h - binder) =
        ligand * Real.log (h' / h) + binder * Real.log (b' / b) - (w * h' - v * h) := by
  rw [Real.log_div hh'.ne' hh.ne', Real.log_div hb'.ne' hb.ne']
  ring

/-- At any point on a fixed local lattice, a positive addition smaller than
half the spacing rounds away. No assumption on tie handling is needed. -/
theorem lost_growth {step spacing : ℝ} (j : ℤ) (hs : 0 < spacing)
    (hp : 0 < step) (hu : step < spacing / 2) :
    spacing * round ((spacing * j + step) / spacing) = spacing * (j : ℝ) := by
  have hz : round (step / spacing) = 0 := by
    rw [round_eq_zero_iff, Set.mem_Ico]
    constructor
    · exact le_trans (by norm_num) (div_pos hp hs).le
    · rw [div_lt_iff₀ hs]
      linarith
  rw [add_comm (spacing * _), add_div, mul_div_cancel_left₀ _ hs.ne', round_add_intCast, hz]
  simp

/-- For a fixed stock even rounded volumes telescope if both calls at
each interior boundary use the same stored endpoint. -/
theorem endpoint_booking (f : ℝ → ℝ) (stored : ℕ → ℝ) (k : ℕ) :
    f (stored k) - f (stored 0) -
      ∑ i ∈ Finset.range k, (f (stored (i+1)) - f (stored i)) = 0 := by
  rw [telescope, sub_self]

/-- Endpoint used by the ledger after 32 exact additions of 2⁻⁵⁴ pL to the
increment of a 1 pL cell. Each individual update above rounds away at 2⁻⁵². -/
theorem dilution_gap {rt n : ℝ} (hrt : 0 < rt) (hn : 0 < n) :
    let dv : ℝ := 1 / 2^54
    dv < (1 / 2^52) / 2 ∧
      -rt * n * Real.log (1 + 32 * dv) < 32 * (-rt * n * Real.log 1) := by
  dsimp only
  rw [Real.log_one, mul_zero, mul_zero]
  exact ⟨by norm_num, mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (neg_neg_of_pos hrt) hn)
    (Real.log_pos (by norm_num))⟩

end
end CellsProofs.Tissue.CellGrowth

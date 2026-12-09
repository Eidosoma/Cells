import Mathlib.InformationTheory.KullbackLeibler.KLFun
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # Finite exchange between a staging volume and a continuum field (FR-84)

For one neutral species, the index runs over distinct voxels of one footprint.
Amounts are in fmol. All voxels and the staging node have the same volume.
Energies below are divided by the common positive conversion factor RT in pJ/fmol.
-/

namespace CellsProofs.Tissue.ContinuumFieldExchange

open InformationTheory
open scoped BigOperators
noncomputable section

variable {ι : Type*} [Fintype ι]

/-- The common linear coefficient includes the voxel volume and concentration reference. -/
def ideal (linear n : ℝ) : ℝ := n * Real.log n + linear * n

def mean (w x : ι → ℝ) : ℝ := ∑ i, w i * x i

/-- The untouched fraction and the returned fraction mix in the original voxel. -/
def blend (w x y : ℝ) : ℝ := (1 - w) * x + w * y

/-- The engine uses `a * phi(x/a)` with `phi` equal to Mathlib's `klFun`. -/
def relative (x a : ℝ) : ℝ := a * klFun (x / a)

def returnHeat (w x y : ℝ) : ℝ :=
  (1 - w) * relative x (blend w x y) + w * relative y (blend w x y)

def stencilHeat (w x y : ι → ℝ) (a b : ℝ) : ℝ :=
  (∑ i, w i * (relative (x i) a - relative (y i) b)) +
  ∑ i, returnHeat (w i) (x i) (y i)

/-- Every staging debit or credit occurs exactly once in the voxel inventory. -/
theorem material_balance (w x y : ι → ℝ) :
    ∑ i, (blend (w i) (x i) (y i) - x i) = mean w y - mean w x := by
  rw [mean, mean, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by unfold blend; ring

/-- In exact arithmetic the pivot remainder returns the pivot's prescribed share. -/
theorem pivot_remainder [DecidableEq ι] (delta : ι → ℝ) (pivot : ι) {total : ℝ}
    (ht : ∑ i, delta i = total) : total - ∑ i ∈ Finset.univ.erase pivot, delta i = delta pivot := by
  have h := Finset.sum_erase_add Finset.univ delta (Finset.mem_univ pivot)
  linarith

theorem uptake_debit (w x b : ℝ) {a : ℝ} (ha : 0 < a) :
    x - blend w x ((b / a) * x) = (w * x / a) * (a - b) := by
  unfold blend
  field_simp [ha.ne']
  ring

theorem secretion_credit (w x m : ℝ) : blend w x (x + m) - x = w * m := by
  unfold blend
  ring

theorem blend_pos {w x y : ℝ} (hw : 0 ≤ w) (hw' : w ≤ 1) (hx : 0 < x) (hy : 0 < y) :
    0 < blend w x y := by
  rcases hw.eq_or_lt with rfl | hp
  · simpa [blend] using hx
  · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr hw') hx.le) (mul_pos hp hy)

private theorem relative_expand (linear : ℝ) {x a : ℝ} (hx : 0 < x) (ha : 0 < a) :
    relative x a = ideal linear x - x * (Real.log a + 1 + linear) + a := by
  rw [relative, klFun_apply, Real.log_div hx.ne' ha.ne', ideal]
  field_simp [ha.ne']
  ring

private theorem weighted_relative (linear : ℝ) (w x : ι → ℝ) {a : ℝ}
    (hs : ∑ i, w i = 1) (hmean : mean w x = a) (hx : ∀ i, 0 < x i) (ha : 0 < a) :
    ∑ i, w i * relative (x i) a = (∑ i, w i * ideal linear (x i)) - ideal linear a := by
  calc
    _ = ∑ i, (w i * ideal linear (x i) - w i * x i * (Real.log a + 1 + linear) + w i * a) :=
      Finset.sum_congr rfl fun i _ => by rw [relative_expand linear (hx i) ha]; ring
    _ = _ := by
      change ∑ i, w i * x i = a at hmean
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul,
        hmean, hs, ideal]
      ring

private theorem return_eq (linear : ℝ) {w x y : ℝ} (hw : 0 ≤ w) (hw' : w ≤ 1)
    (hx : 0 < x) (hy : 0 < y) :
    returnHeat w x y = (1 - w) * ideal linear x + w * ideal linear y -
      ideal linear (blend w x y) := by
  have hp := blend_pos hw hw' hx hy
  rw [returnHeat, relative_expand linear hx hp, relative_expand linear hy hp]
  unfold ideal blend
  ring

/-- Stage free-energy change minus grid free-energy change equals the two heat terms.
For a voxel of volume V, the engine's dimensionless ideal energy uses linear = −log V − 1. -/
theorem energy_balance (linear : ℝ) (w x y : ι → ℝ) {a b : ℝ}
    (hw : ∀ i, 0 ≤ w i) (hw' : ∀ i, w i ≤ 1) (hs : ∑ i, w i = 1)
    (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i) (ha : 0 < a) (hb : 0 < b)
    (hax : mean w x = a) (hby : mean w y = b) :
    ideal linear b - ideal linear a -
      (∑ i, (ideal linear (blend (w i) (x i) (y i)) - ideal linear (x i))) =
        stencilHeat w x y a b := by
  have step (i : ι) : ideal linear (blend (w i) (x i) (y i)) - ideal linear (x i) =
      w i * ideal linear (y i) - w i * ideal linear (x i) - returnHeat (w i) (x i) (y i) := by
    rw [return_eq linear (hw i) (hw' i) (hx i) (hy i)]
    ring
  simp only [step, stencilHeat, mul_sub, Finset.sum_sub_distrib,
    weighted_relative linear w x hs hax hx ha, weighted_relative linear w y hs hby hy hb]
  ring

private theorem relative_nonneg {x a : ℝ} (hx : 0 < x) (ha : 0 < a) : 0 ≤ relative x a :=
  mul_nonneg ha.le (klFun_nonneg (div_nonneg hx.le ha.le))

private theorem return_nonneg {w x y : ℝ} (hw : 0 ≤ w) (hw' : w ≤ 1)
    (hx : 0 < x) (hy : 0 < y) : 0 ≤ returnHeat w x y := by
  have hp := blend_pos hw hw' hx hy
  exact add_nonneg (mul_nonneg (sub_nonneg.mpr hw') (relative_nonneg hx hp))
    (mul_nonneg hw (relative_nonneg hy hp))

private theorem heat_nonneg (w x y : ι → ℝ) {a b : ℝ} (hw : ∀ i, 0 ≤ w i)
    (hw' : ∀ i, w i ≤ 1) (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i)
    (h : ∀ i, relative (y i) b ≤ relative (x i) a) : 0 ≤ stencilHeat w x y a b :=
  add_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sub_nonneg.mpr (h i)))
    (Finset.sum_nonneg fun i _ => return_nonneg (hw i) (hw' i) (hx i) (hy i))

/-- Uptake returns the fraction γ of each drawn voxel amount, so the stage ends at γ a. -/
theorem uptake_stage (w x : ι → ℝ) (γ : ℝ) :
    mean w (fun i => γ * x i) = γ * mean w x := by
  unfold mean
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem uptake_heat_nonneg (w x : ι → ℝ) {γ a : ℝ} (hw : ∀ i, 0 ≤ w i)
    (hw' : ∀ i, w i ≤ 1) (hx : ∀ i, 0 < x i) (ha : 0 < a) (hγ : 0 < γ) (hγ' : γ ≤ 1) :
    0 ≤ stencilHeat w x (fun i => γ * x i) a (γ * a) := by
  apply heat_nonneg _ _ _ hw hw' hx (fun i => mul_pos hγ (hx i))
  intro i
  change (γ * a) * klFun ((γ * x i) / (γ * a)) ≤ relative (x i) a
  rw [mul_div_mul_left _ _ hγ.ne', mul_assoc]
  exact mul_le_of_le_one_left (relative_nonneg (hx i) ha) hγ'

/-- Secretion returns the same increment M to each drawn volume before dilution in its voxel. -/
theorem secretion_stage (w x : ι → ℝ) (m : ℝ) (hs : ∑ i, w i = 1) :
    mean w (fun i => x i + m) = mean w x + m := by
  simp only [mean, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hs, one_mul]

/-- Adding M to both amounts contracts relative entropy by convexity of klFun. -/
theorem secretion_relative_le {x a m : ℝ} (hx : 0 < x) (ha : 0 < a) (hm : 0 ≤ m) :
    relative (x + m) (a + m) ≤ relative x a := by
  have hp := add_pos_of_pos_of_nonneg ha hm
  have hsum : a / (a + m) + m / (a + m) = 1 := by rw [← add_div, div_self hp.ne']
  have h := convexOn_klFun.2 (Set.mem_Ici.mpr (div_nonneg hx.le ha.le))
    (Set.mem_Ici.mpr (zero_le_one : (0 : ℝ) ≤ 1)) (div_nonneg ha.le hp.le)
    (div_nonneg hm hp.le) hsum
  have ratio : a / (a + m) * (x / a) + m / (a + m) * 1 = (x + m) / (a + m) := by
    field_simp [ha.ne', hp.ne']
    ring
  simp only [smul_eq_mul, ratio, klFun_one, mul_zero, add_zero] at h
  calc
    relative (x + m) (a + m) ≤ (a + m) * (a / (a + m) * klFun (x / a)) :=
      mul_le_mul_of_nonneg_left h hp.le
    _ = relative x a := by unfold relative; field_simp [hp.ne']

theorem secretion_heat_nonneg (w x : ι → ℝ) {m a : ℝ} (hw : ∀ i, 0 ≤ w i)
    (hw' : ∀ i, w i ≤ 1) (hx : ∀ i, 0 < x i) (ha : 0 < a) (hm : 0 ≤ m) :
    0 ≤ stencilHeat w x (fun i => x i + m) a (a + m) :=
  heat_nonneg _ _ _ hw hw' hx (fun i => add_pos_of_pos_of_nonneg (hx i) hm)
    (fun i => secretion_relative_le (hx i) ha hm)

theorem zero_exchange (w x : ι → ℝ) (a : ℝ) (hx : ∀ i, 0 < x i) :
    (∀ i, blend (w i) (x i) (x i) = x i) ∧ stencilHeat w x x a a = 0 := by
  have same (i : ι) : blend (w i) (x i) (x i) = x i := by unfold blend; ring
  exact ⟨same, by simp [stencilHeat, returnHeat, same, relative, (hx _).ne', klFun_one]⟩

theorem single_voxel_heat {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    stencilHeat (fun _ : Unit => 1) (fun _ => a) (fun _ => b) a b = 0 := by
  simp [stencilHeat, returnHeat, blend, relative, ha.ne', hb.ne', klFun_one]

/-- A uniform initial field has strictly positive return heat at any fractional weight
when the returned stock differs from the original. Its pre-mixing heat is zero. -/
theorem uniform_split_heat_pos (w : ι → ℝ) {a b : ℝ} (hw : ∀ i, 0 ≤ w i)
    (hw' : ∀ i, w i ≤ 1) (ha : 0 < a) (hb : 0 < b) (hne : a ≠ b)
    (split : ∃ i, 0 < w i ∧ w i < 1) :
    0 < stencilHeat w (fun _ => a) (fun _ => b) a b := by
  simp only [stencilHeat, relative, div_self ha.ne', div_self hb.ne', klFun_one, mul_zero,
    sub_self, Finset.sum_const_zero, zero_add]
  apply Finset.sum_pos' (fun i _ => return_nonneg (hw i) (hw' i) ha hb)
  obtain ⟨i, hi, hi'⟩ := split
  refine ⟨i, Finset.mem_univ _, ?_⟩
  rw [return_eq 0 (hw i) (hw' i) ha hb]
  have h := Real.strictConvexOn_mul_log.2 (Set.mem_Ici.mpr ha.le) (Set.mem_Ici.mpr hb.le)
    hne (sub_pos.mpr hi') hi (sub_add_cancel 1 (w i))
  simpa [ideal, blend, smul_eq_mul] using sub_pos.mpr h

end

end CellsProofs.Tissue.ContinuumFieldExchange

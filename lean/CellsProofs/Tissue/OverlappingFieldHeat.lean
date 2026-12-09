import CellsProofs.Tissue.OverlappingFieldExchange

/-! # Mixing heat for simultaneous neutral field exchange

For one species at one boundary, index the ports with a nonzero transfer.
Inactive ports' allocations remain with the untouched stock. The allocation
scale still comes from the complete footprint. Stocks use one voxel volume as
their basis. Multiply the dimensionless energies by RT in pJ/fmol.
-/

namespace CellsProofs.Tissue.OverlappingFieldHeat

open scoped BigOperators
open CellsProofs.Tissue.ContinuumFieldExchange (ideal mean relative relative_expand
  relative_nonneg weighted_relative secretion_relative_le)
open CellsProofs.Tissue.OverlappingFieldExchange (returned returned_pos return_change)
noncomputable section

variable {P V : Type*} [Fintype P] [Fintype V]

/-- Scaling a voxel's stock and its volume by the same factor scales its free energy. -/
theorem scaled_stage (linear : ℝ) {s n : ℝ} (hs : 0 < s) (hn : 0 < n) :
    ideal (linear - Real.log s) (s * n) = s * ideal linear n := by
  rw [ideal, ideal, Real.log_mul hs.ne' hn.ne']
  ring

def voxelHeat (x : ℝ) (u y : P → ℝ) : ℝ :=
  let m := returned x u y
  (1 - ∑ p, u p) * relative x m + ∑ p, u p * relative (y p) m

theorem voxel_heat_nonneg {x : ℝ} {u y : P → ℝ} (hx : 0 < x) (hu : ∀ p, 0 ≤ u p)
    (hc : ∑ p, u p ≤ 1) (hy : ∀ p, 0 < y p) : 0 ≤ voxelHeat x u y := by
  have hm := returned_pos hx hu hc hy
  exact add_nonneg (mul_nonneg (sub_nonneg.mpr hc) (relative_nonneg hx hm))
    (Finset.sum_nonneg fun p _ => mul_nonneg (hu p) (relative_nonneg (hy p) hm))

/-- Any active parcel whose stock differs from the final voxel releases return heat. -/
theorem voxel_heat_pos {x : ℝ} {u y : P → ℝ} (hx : 0 < x) (hu : ∀ p, 0 ≤ u p)
    (hc : ∑ p, u p ≤ 1) (hy : ∀ p, 0 < y p)
    (different : ∃ p, 0 < u p ∧ y p ≠ returned x u y) : 0 < voxelHeat x u y := by
  have hm := returned_pos hx hu hc hy
  apply add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr hc) (relative_nonneg hx hm))
  apply Finset.sum_pos' (fun p _ => mul_nonneg (hu p) (relative_nonneg (hy p) hm))
  obtain ⟨p, hp, hne⟩ := different
  refine ⟨p, Finset.mem_univ _, mul_pos hp (mul_pos hm ?_)⟩
  have hq := div_nonneg (hy p).le hm.le
  exact lt_of_le_of_ne (InformationTheory.klFun_nonneg hq) (Ne.symm fun hz =>
    hne ((div_eq_one_iff_eq hm.ne').mp ((InformationTheory.klFun_eq_zero_iff hq).mp hz)))

/-- Distribute the untouched parcel's heat in proportion to active volume in this voxel. -/
theorem attributed_return (x : ℝ) (u y : P → ℝ) (h : 0 < ∑ p, u p) :
    (∑ p, (u p * relative (y p) (returned x u y) + u p / (∑ i, u i) *
      ((1 - ∑ i, u i) * relative x (returned x u y)))) = voxelHeat x u y := by
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_div, div_self h.ne', one_mul]
  exact add_comm _ _

theorem voxel_energy_balance (L : ℝ) {x : ℝ} {u y : P → ℝ} (hx : 0 < x)
    (hu : ∀ p, 0 ≤ u p) (hc : ∑ p, u p ≤ 1) (hy : ∀ p, 0 < y p) :
    voxelHeat x u y = (∑ p, u p * (ideal L (y p) - ideal L x)) -
      (ideal L (returned x u y) - ideal L x) := by
  let m := returned x u y
  have hm : 0 < m := returned_pos hx hu hc hy
  change (1 - ∑ p, u p) * relative x m + ∑ p, u p * relative (y p) m = _
  have term (p : P) : u p * relative (y p) m =
      u p * ideal L (y p) - u p * y p * (Real.log m + 1 + L) + u p * m := by
    rw [relative_expand L (hy p) hm]
    ring
  rw [relative_expand L hx hm]
  simp only [term, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul]
  rw [← return_change (ideal L x) u (fun p => ideal L (y p))]
  change _ = returned (ideal L x) u (fun p => ideal L (y p)) - ideal L x -
    (ideal L m - ideal L x)
  have hsum : ∑ p, u p * y p = m - (1 - ∑ p, u p) * x := by
    dsimp [m, returned]
    ring
  rw [hsum]
  unfold returned ideal
  ring

/-- Port free energies use the scaled volume. The pre-mixing term compares
the dispersion around the initial and final means on a whole-voxel basis. -/
def preHeat (s : ℝ) (w x y : V → ℝ) : ℝ :=
  s * ((∑ v, w v * relative (x v) (mean w x)) - ∑ v, w v * relative (y v) (mean w y))

theorem pre_energy_balance (L s : ℝ) (w x y : V → ℝ) (hw : ∑ v, w v = 1)
    (hx : ∀ v, 0 < x v) (hy : ∀ v, 0 < y v) (ha : 0 < mean w x) (hb : 0 < mean w y) :
    s * (ideal L (mean w y) - ideal L (mean w x)) =
      preHeat s w x y + ∑ v, s * w v * (ideal L (y v) - ideal L (x v)) := by
  rw [preHeat, weighted_relative L w x hw rfl hx ha, weighted_relative L w y hw rfl hy hb]
  simp only [mul_assoc, mul_sub, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

theorem uptake_relative_le {x a g : ℝ} (hx : 0 < x) (ha : 0 < a) (hg : 0 < g) (hg' : g ≤ 1) :
    relative (g * x) (g * a) ≤ relative x a := by
  unfold relative
  rw [mul_div_mul_left _ _ hg.ne', mul_assoc]
  exact mul_le_of_le_one_left (relative_nonneg hx ha) hg'

/-- Both return rules contract dispersion at each port, even with mixed directions
across the field. Each row describes either proportional uptake or uniform secretion. -/
theorem pre_heat_nonneg {s : ℝ} (w x y : V → ℝ) (hs : 0 ≤ s) (hw : ∀ v, 0 ≤ w v)
    (hrow : ∑ v, w v = 1) (hx : ∀ v, 0 < x v) (ha : 0 < mean w x)
    (rule : (∃ g, 0 < g ∧ g ≤ 1 ∧ y = fun v => g * x v) ∨
      (∃ m, 0 ≤ m ∧ y = fun v => x v + m)) : 0 ≤ preHeat s w x y := by
  apply mul_nonneg hs (sub_nonneg.mpr (Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_left ?_ (hw v)))
  rcases rule with ⟨g, hg, hg', rfl⟩ | ⟨m, hm, rfl⟩
  · rw [ContinuumFieldExchange.uptake_stage]
    exact uptake_relative_le (hx v) ha hg hg'
  · rw [ContinuumFieldExchange.secretion_stage _ _ _ hrow]
    exact secretion_relative_le (hx v) ha hm

/-- The full staging change minus the grid change is the sum of pre-mixing
and simultaneous voxel return heat, for any allocation respecting voxel capacity. -/
theorem energy_balance (L : ℝ) (w : P → V → ℝ) (s : P → ℝ) (x : V → ℝ) (y : P → V → ℝ)
    (hrow : ∀ p, ∑ v, w p v = 1) (hu : ∀ p v, 0 ≤ s p * w p v)
    (hc : ∀ v, ∑ p, s p * w p v ≤ 1) (hx : ∀ v, 0 < x v) (hy : ∀ p v, 0 < y p v)
    (ha : ∀ p, 0 < mean (w p) x) (hb : ∀ p, 0 < mean (w p) (y p)) :
    (∑ p, s p * (ideal L (mean (w p) (y p)) - ideal L (mean (w p) x))) -
      (∑ v, (ideal L (returned (x v) (fun p => s p * w p v) (fun p => y p v)) - ideal L (x v))) =
      (∑ p, preHeat (s p) (w p) x (y p)) +
        ∑ v, voxelHeat (x v) (fun p => s p * w p v) (fun p => y p v) := by
  simp only [fun p => pre_energy_balance L (s p) (w p) x (y p) (hrow p) hx (hy p) (ha p) (hb p),
    fun v => voxel_energy_balance L (hx v) (fun p => hu p v) (hc v) (fun p => hy p v),
    Finset.sum_add_distrib, Finset.sum_sub_distrib]
  rw [Finset.sum_comm (s := (Finset.univ : Finset P)) (t := (Finset.univ : Finset V))]
  ring

/-- The staging energy change bounds the grid energy change for any mixture of
uptake and secretion across ports. A zero scale leaves a row inactive. -/
theorem energy_drop_nonneg (L : ℝ) (w : P → V → ℝ) (s : P → ℝ) (x : V → ℝ) (y : P → V → ℝ)
    (hs : ∀ p, 0 ≤ s p) (hw : ∀ p v, 0 ≤ w p v) (hrow : ∀ p, ∑ v, w p v = 1)
    (hc : ∀ v, ∑ p, s p * w p v ≤ 1) (hx : ∀ v, 0 < x v) (hy : ∀ p v, 0 < y p v)
    (ha : ∀ p, 0 < mean (w p) x) (hb : ∀ p, 0 < mean (w p) (y p))
    (rule : ∀ p, (∃ g, 0 < g ∧ g ≤ 1 ∧ y p = fun v => g * x v) ∨
      (∃ m, 0 ≤ m ∧ y p = fun v => x v + m)) :
    0 ≤ (∑ p, s p * (ideal L (mean (w p) (y p)) - ideal L (mean (w p) x))) -
      ∑ v, (ideal L (returned (x v) (fun p => s p * w p v) (fun p => y p v)) - ideal L (x v)) := by
  have hu (p : P) (v : V) := mul_nonneg (hs p) (hw p v)
  rw [energy_balance L w s x y hrow hu hc hx hy ha hb]
  exact add_nonneg (Finset.sum_nonneg fun p _ => pre_heat_nonneg _ _ _ (hs p) (hw p) (hrow p) hx (ha p) (rule p))
    (Finset.sum_nonneg fun v _ => voxel_heat_nonneg (hx v) (fun p => hu p v) (hc v) (fun p => hy p v))

/-- Removing zero-transfer ports only reduces the sum of allocated volume in a voxel.
The divisor is computed from every geometric port before choosing the active rows. -/
theorem active_allocation_cap [Nonempty V] (w : P → V → ℝ) (active : P → Bool)
    (hw : ∀ p v, 0 ≤ w p v) (v : V) :
    (∑ p, if active p then OverlappingFieldExchange.share w p v else 0) ≤ 1 := by
  apply le_trans _ ((OverlappingFieldExchange.allocated_le hw v).trans (min_le_left _ _))
  apply Finset.sum_le_sum
  intro p _
  split
  · exact le_rfl
  · exact OverlappingFieldExchange.share_nonneg hw p v

/-- Each returned half occupies equal volume and the two concentrations differ.
The final voxel has exactly its initial stock, yet the return releases heat. -/
theorem counterflow_positive :
    let u := fun _ : Fin 2 => (1 / 2 : ℝ)
    let y := fun p : Fin 2 => if p = 0 then (1 / 2 : ℝ) else 3 / 2
    returned 1 u y = 1 ∧ 0 < voxelHeat 1 u y := by
  dsimp only
  have hm : returned 1 (fun _ : Fin 2 => (1 / 2 : ℝ)) (fun p => if p = 0 then 1 / 2 else 3 / 2) = 1 := by
    norm_num [returned, Fin.sum_univ_two]
  refine ⟨hm, voxel_heat_pos zero_lt_one (fun _ => by norm_num) (by norm_num [Fin.sum_univ_two])
    (fun p => by split <;> norm_num) ⟨0, by norm_num, ?_⟩⟩
  rw [hm]
  norm_num

end
end CellsProofs.Tissue.OverlappingFieldHeat

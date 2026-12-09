import CellsProofs.Tissue.ContinuumFieldExchange
import Mathlib.Data.Finset.Lattice.Fold

/-! # Simultaneous neutral exchange through overlapping footprints (FR-84)

A row of geometric weights represents one port. Each voxel index occurs once in
a row, with repeated footprint slots aggregated. Amounts are in fmol, volumes
in pL. All identities here use exact real arithmetic at one exchange boundary.
-/

namespace CellsProofs.Tissue.OverlappingFieldExchange

open scoped BigOperators
open CellsProofs.Tissue.ContinuumFieldExchange (mean uptake_stage)
noncomputable section

variable {P V : Type*} [Fintype P] [Fintype V]

def load (w : P → V → ℝ) (v : V) : ℝ := ∑ p, w p v

/-- Largest load among this port's active voxels, with a lower bound of one. -/
def divisor [Nonempty V] (w : P → V → ℝ) (p : P) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun v => if 0 < w p v then max 1 (load w v) else 1

section Partition

variable [Nonempty V]

theorem one_le_divisor (w : P → V → ℝ) (p : P) : 1 ≤ divisor w p := by
  obtain ⟨v⟩ := ‹Nonempty V›
  unfold divisor
  apply Finset.le_sup'_of_le _ (Finset.mem_univ v)
  split
  · exact le_max_left _ _
  · exact le_rfl

private theorem load_le_divisor {w : P → V → ℝ} {p : P} {v : V} (h : 0 < w p v) :
    load w v ≤ divisor w p := by
  unfold divisor
  apply Finset.le_sup'_of_le _ (Finset.mem_univ v)
  simp [h]

def share (w : P → V → ℝ) (p : P) (v : V) : ℝ := w p v / divisor w p

theorem share_nonneg {w : P → V → ℝ} (hw : ∀ p v, 0 ≤ w p v) (p : P) (v : V) :
    0 ≤ share w p v := div_nonneg (hw p v) (zero_le_one.trans (one_le_divisor w p))

/-- No voxel is assigned more than its whole volume or more than its geometric load. -/
theorem allocated_le {w : P → V → ℝ} (hw : ∀ p v, 0 ≤ w p v) (v : V) :
    (∑ p, share w p v) ≤ min 1 (load w v) := by
  have hraw : (∑ p, share w p v) ≤ load w v :=
    Finset.sum_le_sum fun p _ => div_le_self (hw p v) (one_le_divisor w p)
  refine le_min ?_ hraw
  by_cases h : 0 < load w v
  · calc
      _ ≤ ∑ p, w p v / load w v := by
        apply Finset.sum_le_sum
        intro p _
        rcases (hw p v).eq_or_lt with he | hp
        · simp [share, ← he]
        · exact div_le_div_of_nonneg_left hp.le h (load_le_divisor hp)
      _ = 1 := by rw [← Finset.sum_div]; exact div_self h.ne'
  · exact hraw.trans ((le_of_not_gt h).trans zero_le_one)

theorem divisor_eq_one_of_no_overload (w : P → V → ℝ) (p : P)
    (h : ∀ v, 0 < w p v → load w v ≤ 1) : divisor w p = 1 := by
  refine le_antisymm (Finset.sup'_le _ _ fun v _ => ?_) (one_le_divisor w p)
  split
  · exact max_le le_rfl (h v ‹_›)
  · exact le_rfl

/-- Scaling both sampled amount and volume by the port factor preserves concentration. -/
theorem sample_concentration (w : P → V → ℝ) (p : P) (x : V → ℝ) {vol : ℝ} (hv : 0 < vol) :
    mean (share w p) x / (vol / divisor w p) = mean (w p) x / vol := by
  have hd := (zero_lt_one.trans_le (one_le_divisor w p)).ne'
  have hs : mean (share w p) x = mean (w p) x / divisor w p := by
    unfold mean share
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun v _ => div_mul_eq_mul_div _ _ _
  rw [hs]
  field_simp [hd, hv.ne']

/-- Reordering the rows before computing their shared loads gives the same shares by name. -/
theorem share_reindex {Q : Type*} [Fintype Q] (e : Q ≃ P) (w : P → V → ℝ) (q : Q) (v : V) :
    share (fun r => w (e r)) q v = share w (e q) v := by
  have hw (i : V) : load (fun r => w (e r)) i = load w i :=
    e.sum_comp (fun p => w p i)
  simp only [share, divisor, hw]

end Partition

/-- Unassigned stock stays in the voxel. Each port returns stock at its own concentration. -/
def returned (x : ℝ) (u y : P → ℝ) : ℝ := (1 - ∑ p, u p) * x + ∑ p, u p * y p

theorem returned_pos {x : ℝ} {u y : P → ℝ} (hx : 0 < x) (hu : ∀ p, 0 ≤ u p)
    (hcap : ∑ p, u p ≤ 1) (hy : ∀ p, 0 < y p) : 0 < returned x u y := by
  by_cases has : ∃ p, 0 < u p
  · obtain ⟨p, hp⟩ := has
    exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr hcap) hx.le)
      (Finset.sum_pos' (fun i _ => mul_nonneg (hu i) (hy i).le)
        ⟨p, Finset.mem_univ _, mul_pos hp (hy p)⟩)
  · have hz (p : P) : u p = 0 := le_antisymm (le_of_not_gt fun h => has ⟨p, h⟩) (hu p)
    simpa [returned, hz] using hx

theorem shared_voxel_pos [Nonempty V] (w : P → V → ℝ) (v : V) {x : ℝ} {y : P → ℝ}
    (hw : ∀ p i, 0 ≤ w p i) (hx : 0 < x) (hy : ∀ p, 0 < y p) :
    0 < returned x (fun p => share w p v) y :=
  returned_pos hx (fun p => share_nonneg hw p v) ((allocated_le hw v).trans (min_le_left _ _)) hy

theorem return_change (x : ℝ) (u y : P → ℝ) :
    returned x u y - x = ∑ p, u p * (y p - x) := by
  simp only [returned, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  ring

/-- Renaming every port and its returned stock together leaves the exact voxel unchanged. -/
theorem return_reindex {Q : Type*} [Fintype Q] (e : Q ≃ P) (x : ℝ) (u y : P → ℝ) :
    returned x (fun q => u (e q)) (fun q => y (e q)) = returned x u y := by
  unfold returned
  rw [e.sum_comp u, e.sum_comp (fun p => u p * y p)]

/-- The grid change is the sum of the actual changes in all staging nodes. -/
theorem material_balance (x : V → ℝ) (u y : P → V → ℝ) (before after : P → ℝ)
    (hin : ∀ p, mean (u p) x = before p) (hout : ∀ p, mean (u p) (y p) = after p) :
    (∑ v, (returned (x v) (fun p => u p v) (fun p => y p v) - x v)) =
      ∑ p, (after p - before p) := by
  simp only [return_change]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro p _
  simpa only [mul_sub, Finset.sum_sub_distrib, mean] using
    congrArg₂ (· - ·) (hout p) (hin p)

/-- Proportional uptake returns the prescribed positive endpoint from its allocated stock. -/
theorem uptake_endpoint (u x : V → ℝ) {a : ℝ} (b : ℝ) (ha : 0 < a) (hin : mean u x = a) :
    mean u (fun v => b / a * x v) = b := by
  rw [uptake_stage, hin, div_mul_cancel₀ _ ha.ne']

/-- Uniform secretion into the allocated volume adds exactly the prescribed increment. -/
theorem secretion_endpoint [Nonempty V] (w : P → V → ℝ) (p : P) (x : V → ℝ) (m : ℝ)
    (hrow : ∑ v, w p v = 1) :
    mean (share w p) (fun v => x v + m * divisor w p) = mean (share w p) x + m := by
  have hd := (zero_lt_one.trans_le (one_le_divisor w p)).ne'
  have hs : ∑ v, share w p v = 1 / divisor w p := by
    simp only [share, ← Finset.sum_div, hrow]
  simp only [mean, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hs]
  field_simp [hd]

/-- Returned stock on a whole-voxel volume basis. The sign of the stage change
selects proportional uptake or uniform secretion independently at each port. -/
def endpointStock (initial before after d : ℝ) : ℝ :=
  if after ≤ before then after / before * initial else initial + (after - before) * d

theorem endpointStock_pos {x a b d : ℝ} (hx : 0 < x) (ha : 0 < a) (hb : 0 < b) (hd : 0 < d) :
    0 < endpointStock x a b d := by
  unfold endpointStock
  split
  · exact mul_pos (div_pos hb ha) hx
  · exact add_pos hx (mul_pos (sub_pos.mpr (lt_of_not_ge ‹_›)) hd)

theorem exchange_conserves [Nonempty V] (w : P → V → ℝ) (x : V → ℝ) (a b : P → ℝ)
    (hrow : ∀ p, ∑ v, w p v = 1) (hin : ∀ p, mean (share w p) x = a p) (ha : ∀ p, 0 < a p) :
    (∑ v, (returned (x v) (fun p => share w p v)
      (fun p => endpointStock (x v) (a p) (b p) (divisor w p)) - x v)) = ∑ p, (b p - a p) := by
  apply material_balance x (share w)
    (fun p v => endpointStock (x v) (a p) (b p) (divisor w p)) a b hin
  intro p
  by_cases h : b p ≤ a p
  · simpa only [endpointStock, if_pos h] using uptake_endpoint (share w p) x (b p) (ha p) (hin p)
  · simp only [endpointStock, if_neg h]
    rw [secretion_endpoint w p x _ (hrow p), hin p]
    ring

/-- Both nearest ports draw half of the single shared voxel. -/
theorem nearest_two_shares (p : Fin 2) :
    share (fun (_ : Fin 2) (_ : Unit) => (1 : ℝ)) p () = 1 / 2 := by
  have hu : (Finset.univ : Finset Unit) = {()} := by ext v; simp
  norm_num [share, divisor, load, hu, Fin.sum_univ_two]

/-- Two nearest ports share a full voxel equally. Its exact stock is the sum of their
positive endpoints, even when both endpoints are extremely small. -/
theorem shared_two_endpoints (initial : ℝ) (b : Fin 2 → ℝ) :
    returned initial (fun _ : Fin 2 => 1 / 2) (fun p => 2 * b p) = b 0 + b 1 := by
  simp only [returned, Fin.sum_univ_two]
  ring

end

end CellsProofs.Tissue.OverlappingFieldExchange

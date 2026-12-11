import CellsProofs.Tissue.OverlappingFieldExchange
import CellsProofs.Tissue.DivisionBridge

/-! # One inventory through exchange, division and resampling

Track a single conserved amount in fmol. Each interval has its own finite type of
active ports. A sampled stock is a copy of material still present on the grid.
Only the change of a live copy relative to its latched sample enters inventory.
Positive pending transfer denotes uptake by the cells.
-/

namespace CellsProofs.Tissue.MovingPortInventory

open CellsProofs.Tissue.ContinuumFieldExchange (mean)
open CellsProofs.Tissue.OverlappingFieldExchange
noncomputable section

variable {P Q V : Type*} [Fintype P] [Fintype Q] [Fintype V]

/-- Includes all cells and other finite non-port nodes in `bulk`. -/
def inventory (bulk : ℝ) (grid : V → ℝ) (sample live : P → ℝ) : ℝ :=
  bulk + (∑ v, grid v) + ∑ p, (live p - sample p)

theorem restage (bulk : ℝ) (grid : V → ℝ) (sample : P → ℝ) :
    inventory bulk grid sample sample = bulk + ∑ v, grid v := by
  simp [inventory]

/-- The engine's field_interval_uptake_fmol uses the opposite sign to
the pending exterior correction. Adding it would double the cell gain. -/
theorem subtract_pending_uptake (bulk : ℝ) (grid : V → ℝ) (sample live : P → ℝ) :
    inventory bulk grid sample live =
      bulk + (∑ v, grid v) - ∑ p, (sample p - live p) := by
  simp only [inventory, Finset.sum_sub_distrib]
  ring

/-- The grid stays fixed during the inner steps. Different ports can have opposite fluxes. -/
theorem pending_balance (bulk : ℝ) (grid : V → ℝ) (sample uptake : P → ℝ) :
    inventory (bulk + ∑ p, uptake p) grid sample (fun p => sample p - uptake p) =
      inventory bulk grid sample sample := by
  rw [restage]
  simp only [inventory, Finset.sum_sub_distrib]
  ring

/-- The old port table and its old footprint determine the entire deposit. -/
def deposit [Nonempty V] (w : P → V → ℝ) (grid : V → ℝ) (sample live : P → ℝ) (v : V) : ℝ :=
  returned (grid v) (fun p => share w p v)
    (fun p => endpointStock (grid v) (sample p) (live p) (divisor w p))

theorem deposit_balance [Nonempty V] (bulk : ℝ) (w : P → V → ℝ) (grid : V → ℝ)
    (sample live : P → ℝ) (hw : ∀ p, ∑ v, w p v = 1)
    (hs : ∀ p, mean (share w p) grid = sample p) (hp : ∀ p, 0 < sample p) :
    bulk + (∑ v, deposit w grid sample live v) = inventory bulk grid sample live := by
  have h : (∑ v, deposit w grid sample live v) - (∑ v, grid v) =
      ∑ p, (live p - sample p) := by
    rw [← Finset.sum_sub_distrib]
    exact exchange_conserves w grid sample live hw hs hp
  rw [inventory, ← h]
  ring

/-- After deposit, diffusion contributes only the signed net boundary supply.
The daughters share the post-exchange mother stock with opposite carrier corrections.
The new active set, positions and partition can all change at this boundary. -/
theorem split_and_resample [Nonempty V] (mother other fraction carrier supply : ℝ)
    (w : P → V → ℝ) (grid nextGrid : V → ℝ) (sample live : P → ℝ) (fresh : Q → ℝ)
    (hw : ∀ p, ∑ v, w p v = 1) (hs : ∀ p, mean (share w p) grid = sample p)
    (hp : ∀ p, 0 < sample p)
    (hdiff : (∑ v, nextGrid v) = (∑ v, deposit w grid sample live v) + supply) :
    inventory (other + ((fraction * mother + carrier) + ((1 - fraction) * mother - carrier)))
        nextGrid fresh fresh = inventory (other + mother) grid sample live + supply := by
  rw [DivisionBridge.species_balance, restage, hdiff, ← deposit_balance _ w grid sample live hw hs hp]
  ring

/-- Adding the full copies at two restaging boundaries introduces this spurious change,
even with zero transport, unchanged total cell amount and the same grid. -/
theorem raw_sum_change (bulk : ℝ) (grid : V → ℝ) (old : P → ℝ) (fresh : Q → ℝ) :
    (bulk + (∑ v, grid v) + ∑ q, fresh q) - (bulk + (∑ v, grid v) + ∑ p, old p) =
      (∑ q, fresh q) - ∑ p, old p := by ring

/-- Two disjoint 2 fmol voxels, first one active port and then two.
The physical inventory stays at four even though the raw sum grows by two. -/
theorem disjoint_activation :
    let x := fun _ : Fin 2 => (2 : ℝ)
    let old := fun _ : Unit => (2 : ℝ)
    let fresh := fun _ : Fin 2 => (2 : ℝ)
    inventory 0 x old old = 4 ∧ inventory 0 x fresh fresh = 4 ∧
      ((∑ v, x v) + ∑ q, fresh q) - ((∑ v, x v) + ∑ p, old p) = 2 := by
  norm_num [restage, Fin.sum_univ_two]

/-- On one persistent storage slot, subtract its change from the cumulative
restage ledger to recover all signed debits. An inactive interval can be
represented by an unchanged slot and zero debit. -/
theorem accumulated_debit (slot latched : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ Finset.range n, (latched i - slot i)) - (slot n - slot 0) =
      ∑ i ∈ Finset.range n, (latched i - slot (i + 1)) := by
  rw [← Finset.sum_range_sub slot n, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

end

end CellsProofs.Tissue.MovingPortInventory

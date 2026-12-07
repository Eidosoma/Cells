import CellsProofs.Chemistry.LineageFission
import CellsProofs.Chemistry.SharedPool
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise

/-! # Both daughters in a population sharing one finite bath (FR-73) -/

namespace CellsProofs.Chemistry.BranchingDivision

/-- A projection onto one species. Birth slots retain an entry for each life,
including extinct ones. A slot may be used again after extinction. -/
structure State (Slot : Type*) where
  material : SharedPool.State Slot
  alive : Slot → Bool
  births : List Slot
  splitParents : List Slot

variable {Slot : Type*} [DecidableEq Slot]

def divided (s : State Slot) (i j : Slot) (first second : ℕ) : State Slot where
  material := ⟨s.material.pool, Function.update (Function.update s.material.slots i first) j second⟩
  alive := Function.update s.alive j true
  births := i :: j :: s.births
  splitParents := i :: s.splitParents

def rankedSide {n k : ℕ} (rank : Fin n ≃ Fin n) (hk : k ≤ n) (v : Fin n) : Bool :=
  decide (v ∈ LineageFission.rankedFirst rank hk)

/-- A split uses the parent's ranked occupied places once. The first daughter
uses the parent's slot and the second uses a distinct, vacant slot. Extinction
closes an already empty slot after the final release into the bath. -/
inductive Step : State Slot → State Slot → Prop where
  | exchange (s : State Slot) (after : SharedPool.State Slot)
      (move : SharedPool.Transfer s.material after)
      (inactive : ∀ i, s.alive i = false → after.slots i = s.material.slots i) :
      Step s { s with material := after }
  | divide (s : State Slot) (i j : Slot) (active : s.alive i = true)
      (vacant : s.alive j = false) (empty : s.material.slots j = 0)
      (n k : ℕ) (rank : Fin n ≃ Fin n) (hk : k ≤ n) (marked : Fin n → Bool)
      (parent : s.material.slots i = VesiclePopulation.parentCount marked true) :
      Step s (divided s i j (VesiclePopulation.daughterCount marked (rankedSide rank hk) true true)
        (VesiclePopulation.daughterCount marked (rankedSide rank hk) false true))
  | extinct (s : State Slot) (i : Slot) (active : s.alive i = true)
      (empty : s.material.slots i = 0) : Step s { s with alive := Function.update s.alive i false }

variable [Fintype Slot]

private theorem update_size (x : Slot → ℕ) (i : Slot) (b : ℕ) :
    ReservoirExchange.size (Function.update x i b) + x i = ReservoirExchange.size x + b := by
  unfold ReservoirExchange.size
  have newSum := Finset.sum_update_of_mem (Finset.mem_univ i) x b
  have oldSum := Finset.sum_update_of_mem (Finset.mem_univ i) x (x i)
  rw [Function.update_eq_self] at oldSum
  omega

theorem split_inventory (s : State Slot) {i j : Slot} (distinct : j ≠ i)
    (empty : s.material.slots j = 0) {a b : ℕ} (cut : a + b = s.material.slots i) :
    SharedPool.inventory (divided s i j a b).material = SharedPool.inventory s.material := by
  have h₁ := update_size s.material.slots i a
  have h₂ := update_size (Function.update s.material.slots i a) j b
  rw [Function.update_of_ne distinct, empty] at h₂
  dsimp only [SharedPool.inventory, divided]
  omega

theorem step_accounts {s t : State Slot} (step : Step s t) :
    SharedPool.inventory t.material = SharedPool.inventory s.material ∧
    t.births.length + 2 * s.splitParents.length = s.births.length + 2 * t.splitParents.length := by
  cases step with
  | exchange _ move _ => exact ⟨(SharedPool.event_inventory move).symm, rfl⟩
  | extinct => exact ⟨rfl, rfl⟩
  | divide i j active vacant empty n k rank hk marked parent =>
    have distinct : j ≠ i := by rintro rfl; simp_all
    have cut := LineageFission.binary_inventory marked (rankedSide rank hk) true
    exact ⟨split_inventory s distinct empty (cut.trans parent.symm), by simp [divided]; omega⟩

/-- Every committed prefix preserves bath plus all slots and records two births
per split. This also covers a run that stops when the next daughter has no slot. -/
theorem history_inventory_and_lives {s t : State Slot}
    (founder : s.births.length = 1 + 2 * s.splitParents.length)
    (moves : Relation.ReflTransGen Step s t) :
    SharedPool.inventory t.material = SharedPool.inventory s.material ∧
    t.births.length = 1 + 2 * t.splitParents.length := by
  induction moves with
  | refl => exact ⟨rfl, founder⟩
  | tail _ step ih =>
    obtain ⟨mass, lives⟩ := step_accounts step
    exact ⟨mass.trans ih.1, by have h := ih.2; omega⟩

end CellsProofs.Chemistry.BranchingDivision

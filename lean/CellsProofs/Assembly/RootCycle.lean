import Mathlib.Combinatorics.SimpleGraph.Acyclic

/-! # Cycle detection in the rooted assembly pool

On an accepted state the occupied sites form one connected bond graph. Each
active bit in the 32-bit bond mask names a distinct unordered pair of occupied
sites. The observable compares the numbers of set bits in the two masks.
-/

namespace CellsProofs.Assembly.RootCycle

/-- All occupied slots, including the high bit if it is set. In the pool the
unused bits of both words are zero. -/
def marked (word : BitVec 32) : Finset (Fin 32) :=
  Finset.univ.filter (fun i => word.getLsbD i.val)

def cycleIndex (occupied bonds : BitVec 32) : Bool :=
  decide ((marked occupied).card ≤ (marked bonds).card)

variable {occupied bonds : BitVec 32}

/-- Decode a set bond bit into its unordered endpoints. The domain and codomain
types make both endpoints occupied by construction. -/
def graph (ends : ↥(marked bonds) → Sym2 ↥(marked occupied)) : SimpleGraph ↥(marked occupied) :=
  SimpleGraph.fromEdgeSet (Set.range ends)

theorem edge_count (ends : ↥(marked bonds) → Sym2 ↥(marked occupied))
    (unique : Function.Injective ends) (noLoops : ∀ b, ¬(ends b).IsDiag) :
    Nat.card (graph ends).edgeSet = (marked bonds).card := by
  have edges : (graph ends).edgeSet = Set.range ends := by
    rw [graph, SimpleGraph.edgeSet_fromEdgeSet]
    ext e
    constructor
    · exact fun h => h.1
    · rintro ⟨b, rfl⟩
      exact ⟨⟨b, rfl⟩, noLoops b⟩
  rw [edges, Nat.card_range_of_injective unique, Nat.card_eq_fintype_card, Fintype.card_coe]

/-- The branch taken by the native count comparison agrees with existence of a
cycle in Mathlib's walk sense on every admitted connected graph. -/
theorem index_iff_cycle (ends : ↥(marked bonds) → Sym2 ↥(marked occupied))
    (unique : Function.Injective ends) (noLoops : ∀ b, ¬(ends b).IsDiag)
    (connected : (graph ends).Connected) :
    cycleIndex occupied bonds = true ↔
      ∃ v, ∃ walk : (graph ends).Walk v v, walk.IsCycle := by
  classical
  let G := graph ends
  have hv : Nat.card ↥(marked occupied) = (marked occupied).card := by
    rw [Nat.card_eq_fintype_card, Fintype.card_coe]
  have he : Nat.card G.edgeSet = (marked bonds).card := edge_count ends unique noLoops
  have lower := connected.card_vert_le_card_edgeSet_add_one
  change Nat.card ↥(marked occupied) ≤ Nat.card G.edgeSet + 1 at lower
  rw [hv, he] at lower
  have tree : G.IsTree ↔ (marked bonds).card + 1 = (marked occupied).card := by
    rw [SimpleGraph.isTree_iff_connected_and_card, he, hv, and_iff_right connected]
  have acyclic : G.IsAcyclic ↔ G.IsTree := ⟨fun h => ⟨connected, h⟩, (·.IsAcyclic)⟩
  change decide ((marked occupied).card ≤ (marked bonds).card) = true ↔
    ∃ v, ∃ walk : G.Walk v v, walk.IsCycle
  rw [decide_eq_true_eq, ← not_iff_not]
  simp only [not_exists]
  change ¬(marked occupied).card ≤ (marked bonds).card ↔ G.IsAcyclic
  rw [acyclic, tree]
  omega

end CellsProofs.Assembly.RootCycle
